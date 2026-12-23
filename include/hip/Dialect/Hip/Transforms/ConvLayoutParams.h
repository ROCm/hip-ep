/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- ConvLayoutParams.h - Per-arch data of the conv rules ---------------===//
//
// The fitted values of the Winograd rules, one parameter set per arch:
// whether Winograd is on by default, the gate list and the instance
// threshold. The passes and the driver hold no number of their own; they
// find the set of the arch (findConvLayoutParams) and evaluate it. An arch
// without a set takes convLayoutParamsNone(), never a neighbour's values.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_DIALECT_HIP_TRANSFORMS_CONVLAYOUTPARAMS_H
#define HIP_DIALECT_HIP_TRANSFORMS_CONVLAYOUTPARAMS_H

#include "hip/Dialect/Hip/Transforms/WinogradGate.h"

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/StringRef.h>

#include <optional>
#include <string>
#include <vector>

namespace mlir::hip {

struct ConvLayoutParams {
  /// What an arch name is matched with: a full name ("gfx1151") or a family
  /// ("gfx115x", "gfx11").
  std::string key;
  /// Winograd is on when HIPDNN_EP_WINOGRAD is unset.
  bool winogradDefaultOn = false;

  /// The gate: whether the Winograd kernel beats the rocMLIR conv.
  ClauseList gateCF;

  /// N * C * K from which the 8-wave instance runs a Winograd conv.
  int64_t eightWaveWork = 0;
};

/// The parameter sets of the arches that have a fit.
llvm::ArrayRef<ConvLayoutParams> convLayoutParamsTable();

/// The set of an arch without a fit.
const ConvLayoutParams &convLayoutParamsNone();

/// The entry of \p table for \p arch (target features after ':' are
/// ignored): its full name, else its families from the longest prefix
/// ("gfx1151", "gfx115x", "gfx11"). Null when no key matches.
const ConvLayoutParams *
findConvLayoutParams(llvm::StringRef arch,
                     llvm::ArrayRef<ConvLayoutParams> table);

/// The set of \p arch: its entry of convLayoutParamsTable(), else
/// convLayoutParamsNone(). \p arch can be a key ("none" included).
const ConvLayoutParams &findConvLayoutParams(llvm::StringRef arch);

/// The gate of hip-winograd-conv: whether the Winograd kernel runs the conv.
bool winogradGate(const ConvLayoutParams &params, const ConvShape &shape);

/// The waves of the instance that runs an [N, C, H, W] -> [N, K, H, W]
/// Winograd conv: 8 when N * C * K is at least the set's eightWaveWork, else
/// 4.
int64_t winogradWaves(const ConvLayoutParams &params, int64_t n, int64_t c,
                      int64_t k);

} // namespace mlir::hip

#endif // HIP_DIALECT_HIP_TRANSFORMS_CONVLAYOUTPARAMS_H
