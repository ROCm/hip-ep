/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- ConvLayoutParams.h - Per-arch data of the conv rules ---------------===//
//
// The fitted values of the Winograd and channels-last rules, one parameter
// set per arch: whether the layout and Winograd are on by default, the
// Winograd forms validated on the arch, the gate lists, the Winograd load
// list and the instance threshold. The passes and the driver hold no number
// of their own; they find the set of the arch (findConvLayoutParams) and
// evaluate it. An arch without a set takes convLayoutParamsNone(), never a
// neighbour's values.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_DIALECT_HIP_TRANSFORMS_CONVLAYOUTPARAMS_H
#define HIP_DIALECT_HIP_TRANSFORMS_CONVLAYOUTPARAMS_H

#include "hip/RocMlir/Transforms/WinogradGate.h"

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

/// The forms of the Winograd kernel beside the general channels-first one.
/// A form is used on an arch only after the numeric suites passed there.
enum WinogradForm : unsigned {
  /// The result stored channels-last.
  kWinogradFormStore = 1u << 0,
  /// The input loaded channels-last (by the load list, wLoad).
  kWinogradFormLoad = 1u << 1,
  /// A DepthToSpace source read in place, channels-last.
  kWinogradFormViewD2s = 1u << 2,
  /// The source of a nearest 2x upsample read in place.
  kWinogradFormViewUp2 = 1u << 3,
  /// A channels-first conv with an odd H or W runs the odd shape class
  /// (bit-identical to the general instance).
  kWinogradFormOddClass = 1u << 4,
};

/// Where the runtime's depthwise window kernel (depthwise_window_abi.h) is
/// faster than a rocMLIR kernel that fuses no computation.
struct DepthwiseWindowParams {
  /// The smallest output height and width. The kernel computes whole tiles, so
  /// a small output wastes most of its one tile.
  int64_t minOutputSide = 0;
  /// The smallest filter side in f32.
  int64_t minFilterF32 = 0;
  /// The smallest filter side in f16 when the output fills less than two
  /// thirds of the kernel's tiles. With fuller tiles every filter runs there.
  int64_t minFilterPartTilesF16 = 0;
  /// The filter taps (output elements times filter size) that earn back the
  /// launch of a transpose, or of another view that the rocMLIR kernel would
  /// take.
  int64_t minTapsWithView = 0;
};

struct ConvLayoutParams {
  /// What an arch name is matched with: a full name ("gfx1151") or a family
  /// ("gfx115x", "gfx11").
  std::string key;
  /// Which fit the values come from. Part of the artifact target while
  /// Winograd is on, so it changes with every change of a value below.
  std::string fit;
  /// Winograd is on when HIPDNN_EP_WINOGRAD is unset.
  bool winogradDefaultOn = false;
  /// The channels-last layout is on when HIPDNN_EP_ROCMLIR_CHANNELS_LAST is
  /// unset.
  bool layoutDefaultOn = false;
  /// The Winograd forms (WinogradForm bits) the layout uses on this arch.
  unsigned winogradForms = 0;

  /// The gate against a channels-first rocMLIR conv; the only gate list read
  /// when the channels-last layout is off.
  ClauseList gateCF;
  /// With the layout on, the gate of a conv that stays channels-first.
  /// Absent: gateCF.
  std::optional<ClauseList> gateCFFit;
  /// With the layout on, the gate of a conv that can read channels-last
  /// (not one whose input is known to stay channels-first). Absent: the
  /// channels-first list in force.
  std::optional<ClauseList> gateCL;
  std::vector<GateTableEntry> gateTable;

  /// Which Winograd convs load a channels-last input. Absent: none.
  std::optional<ClauseList> wLoad;
  /// wLoad holds behind a Winograd conv too, not only behind other
  /// producers.
  bool loadBehindWinograd = false;

  /// N * C * K from which the 8-wave instance runs a Winograd conv.
  int64_t eightWaveWork = 0;

  /// Absent: rocMLIR compiles every depthwise conv. The runtime launches the
  /// window kernel on the same arches only (deviceHasDepthwiseWindowKernel in
  /// conv_kernel.hip).
  std::optional<DepthwiseWindowParams> depthwiseWindow;
};

/// The parameter sets of the arches that have a fit.
llvm::ArrayRef<ConvLayoutParams> convLayoutParamsTable();

/// The set of an arch without a fit.
const ConvLayoutParams &convLayoutParamsNone();

/// The entry of \p table for \p arch (target features after ':' are
/// ignored): its full name, else the key it is an alias of (gfx1150,
/// gfx1152, gfx1153, gfx1170-gfx1172: "layout-only"), else its families from
/// the longest prefix ("gfx1151", "gfx115x", "gfx11"). Null when no key
/// matches.
const ConvLayoutParams *
findConvLayoutParams(llvm::StringRef arch,
                     llvm::ArrayRef<ConvLayoutParams> table);

/// The set of \p arch: its entry of convLayoutParamsTable(), else
/// convLayoutParamsNone(). \p arch can be a key ("none" included).
const ConvLayoutParams &findConvLayoutParams(llvm::StringRef arch);

/// The gate of hip-winograd-conv: whether the Winograd kernel runs the conv.
/// \p channelsLast: the rocMLIR conv it competes with can read
/// channels-last. \p layoutOn: the channels-last layout is on for this
/// compile.
bool winogradGate(const ConvLayoutParams &params, const ConvShape &shape,
                  bool channelsLast, bool layoutOn);

/// The waves of the instance that runs an [N, C, H, W] -> [N, K, H, W]
/// Winograd conv: 8 when N * C * K is at least the set's eightWaveWork, else
/// 4.
int64_t winogradWaves(const ConvLayoutParams &params, int64_t n, int64_t c,
                      int64_t k);

/// Whether a residual-class instance (the instances of the residual, of the
/// channels-last store and load and of the view reads) is compiled for this
/// configuration and \p channels input channels: fold-at-end with the T
/// store, 4 waves for any C, 8 waves for C a multiple of 16.
bool hasResidualClassInstance(int64_t waves, bool foldAtEnd, bool fullTransform,
                              int64_t channels);

/// Whether a layout or view form (output_nhwc, input_nhwc, input_view)
/// leaves the conv on the configuration its channels-first form runs: a
/// residual-class instance exists for that configuration. A conv for which
/// this is false keeps the channels-first form, so the layout never changes
/// the instance of a conv (the instance families round differently where
/// the scaled input transform is subnormal, and the outputs of the two
/// layouts must be the same bits).
bool winogradFormKeepsInstance(const ConvLayoutParams &params, int64_t n,
                               int64_t c, int64_t k);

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
