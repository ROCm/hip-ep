/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- ConvLayoutParams.h - Per-arch data of the conv rules ---------------===//
//
// The fitted values of the Winograd and channels-last rules, one parameter
// set per arch: the gate lists, the Winograd load list and the instance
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

/// One measured shape whose verdict the clause lists cannot give; it wins
/// over the lists.
struct GateTableEntry {
  ConvShape shape;
  bool channelsLast; // the layout the entry was measured in
  bool winograd;
};

/// The cost terms of the conv rewrites around a channel concat and an add
/// (ConvFusion.h), in microseconds. The work of the convs is the same in
/// both forms of a site and is not part of the rule.
struct ConvFusionParams {
  /// What one more conv kernel costs beyond its work: launching it, and the
  /// part of a small conv's time that does not shrink with its work.
  double kernelUs = 0;
  /// A copy kernel of one contiguous span (a slice into a concat): fixed
  /// part, and per MiB copied.
  double copyUs = 0;
  double copyUsPerMiB = 0;
  /// A copy kernel that samples its source at a step.
  double sampledCopyUs = 0;
  double sampledCopyUsPerMiB = 0;
  /// What a conv kernel loses when it reads its input channels-first where
  /// it could read it channels-last: a tensor that a concat or a copy reads
  /// stays channels-first for every kernel that reads it.
  double channelsFirstReadUs = 0;
  /// A rewrite needs this much gain: the two directions of a site (one conv
  /// over the concat, two convs and an add) then never both qualify.
  double marginUs = 0;
  /// For measurements: every site that qualifies by its form is rewritten,
  /// whatever its cost.
  bool force = false;
};

struct ConvLayoutParams {
  /// What an arch name is matched with: a full name ("gfx1151") or a family
  /// ("gfx115x", "gfx11").
  std::string key;
  /// Which fit the values come from. Part of the artifact target, so it
  /// changes with every change of a value below.
  std::string fit;
  /// Winograd is on when HIPDNN_EP_WINOGRAD is unset.
  bool winogradDefaultOn = false;

  /// The gate against a channels-first rocMLIR conv; the only gate list read
  /// when the channels-last layout is off.
  ClauseList gateCF;
  /// With the layout on, the gate of a conv that stays channels-first.
  /// Absent: gateCF.
  std::optional<ClauseList> gateCFFit;
  /// With the layout on, the gate of a conv that reads channels-last.
  /// Absent: the channels-first list in force.
  std::optional<ClauseList> gateCL;
  std::vector<GateTableEntry> gateTable;

  /// Which Winograd convs load a channels-last input. Absent: none.
  std::optional<ClauseList> wLoad;
  /// wLoad holds behind a Winograd conv too, not only behind other
  /// producers.
  bool loadBehindWinograd = false;

  /// N * C * K from which the 8-wave instance runs a Winograd conv.
  int64_t eightWaveWork = 0;

  /// The cost terms of the conv rewrites around a concat and an add. Absent:
  /// none of them runs (the sibling merge and the concat split keep the
  /// rules they had).
  std::optional<ConvFusionParams> fusion;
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
/// \p channelsLast: the rocMLIR conv it competes with would read
/// channels-last. \p layoutOn: the channels-last layout is on for this
/// compile.
bool winogradGate(const ConvLayoutParams &params, const ConvShape &shape,
                  bool channelsLast, bool layoutOn);

/// The Winograd convs that load a channels-last input [N, H, W, C].
struct WinogradLoadRule {
  /// Absent: none.
  std::optional<ClauseList> list;
  /// Behind a Winograd conv too.
  bool behindWinograd = false;

  bool admits(const ConvShape &shape) const {
    return list && evalClauseList(*list, shape) == ClauseVerdict::ChannelsLast;
  }
};

/// The load rule named by \p text: "off" (also "" and "0"), none; "params",
/// the one of \p params; "<channels>[:all]", for tests and measurements, at
/// most that many input channels at every size, behind a producer that is
/// not a Winograd conv, or with ":all" behind any.
WinogradLoadRule winogradLoadRule(const ConvLayoutParams &params,
                                  llvm::StringRef text);

} // namespace mlir::hip

#endif // HIP_DIALECT_HIP_TRANSFORMS_CONVLAYOUTPARAMS_H
