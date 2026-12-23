/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- ConvLayoutParams.cpp - Per-arch data of the conv rules -------------===//
//
// The table of parameter sets and its lookup. The values of a set come from
// timings on that arch. A shape is written C x K @ H x W.
//
//===----------------------------------------------------------------------===//

#include "hip/Dialect/Hip/Transforms/ConvLayoutParams.h"

#include <llvm/ADT/SmallVector.h>

using namespace mlir::hip;

namespace {

using F = ConvFeature;
using V = ClauseVerdict;

// The gate against a channels-first rocMLIR conv: a channel / spatial-size
// heuristic, minus the band where the tuned rocMLIR convs are faster (both
// channel counts >= 511 at a side <= 32).
ClauseList gateChannelsFirst() {
  return {{
              {{atLeast(F::MinC, 511), atMost(F::MinSide, 32)}, V::Direct},
              {{below(F::InC, 8)}, V::Direct},
              {{below(F::InC, 16), above(F::MaxC, 16)}, V::Direct},
              {{atLeast(F::Filter, 700000)}, V::Direct},
              {{atLeast(F::MinC, 224), atMost(F::MinSide, 32)}, V::Winograd},
              {{atLeast(F::MinC, 224), atLeast(F::MinSide, 48),
                within(F::OutC, 288, 384)},
               V::Winograd},
              {{atLeast(F::MinC, 224)}, V::Direct},
              {{atLeast(F::MinC, 128), atLeast(F::MinSide, 128)}, V::Direct},
          },
          V::Winograd};
}

// From per-shape timings of the compiled Winograd instances on gfx1151: four
// waves win on nearly every shape, eight when N * C * K is about 1.5M and up.
constexpr int64_t kEightWaveWorkGfx1151 = 1500000;

// Not fitted: Winograd is opt-in, with the gate of gfx1151.
ConvLayoutParams buildNone() {
  ConvLayoutParams none;
  none.key = "none";
  none.winogradDefaultOn = false;
  none.gateCF = gateChannelsFirst();
  none.eightWaveWork = kEightWaveWorkGfx1151;
  return none;
}

std::vector<ConvLayoutParams> buildTable() {
  std::vector<ConvLayoutParams> table;
  ConvLayoutParams gfx1151;
  gfx1151.key = "gfx1151";
  gfx1151.winogradDefaultOn = true;
  gfx1151.gateCF = gateChannelsFirst();
  gfx1151.eightWaveWork = kEightWaveWorkGfx1151;
  table.push_back(std::move(gfx1151));
  return table;
}

} // namespace

llvm::ArrayRef<ConvLayoutParams> mlir::hip::convLayoutParamsTable() {
  static const std::vector<ConvLayoutParams> table = buildTable();
  return table;
}

const ConvLayoutParams &mlir::hip::convLayoutParamsNone() {
  static const ConvLayoutParams none = buildNone();
  return none;
}

const ConvLayoutParams *
mlir::hip::findConvLayoutParams(llvm::StringRef arch,
                                llvm::ArrayRef<ConvLayoutParams> table) {
  // The processor only: an arch string may carry target features
  // (gfx1151:xnack-).
  const llvm::StringRef name = arch.split(':').first.trim();
  // gfx1151 -> gfx1151, gfx115x, gfx11.
  llvm::SmallVector<std::string, 4> keys;
  keys.push_back(name.str());
  if (name.size() > 2) {
    keys.push_back(name.drop_back(1).str() + "x");
    keys.push_back(name.drop_back(2).str());
  }
  for (const std::string &key : keys)
    for (const ConvLayoutParams &params : table)
      if (params.key == key)
        return &params;
  return nullptr;
}

const ConvLayoutParams &mlir::hip::findConvLayoutParams(llvm::StringRef arch) {
  if (const ConvLayoutParams *params =
          findConvLayoutParams(arch, convLayoutParamsTable()))
    return *params;
  return convLayoutParamsNone();
}

bool mlir::hip::winogradGate(const ConvLayoutParams &params,
                             const ConvShape &shape) {
  return evalClauseList(params.gateCF, shape) == ClauseVerdict::Winograd;
}

int64_t mlir::hip::winogradWaves(const ConvLayoutParams &params, int64_t n,
                                 int64_t c, int64_t k) {
  return n * c * k >= params.eightWaveWork ? 8 : 4;
}
