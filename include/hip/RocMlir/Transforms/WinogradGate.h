/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- WinogradGate.h - Clause lists over the shape of a conv -------------===//
//
// The evaluator of the conv rules: whether an eligible fp16 3x3 stride-1
// pad-1 conv runs as a Winograd kernel or as a rocMLIR conv (the gate of
// hip-winograd-conv), and whether a Winograd conv loads a channels-last
// input (hip-rocmlir-channels-last). A rule is a clause list: ordered
// clauses, each a conjunction of closed ranges on integer features of the
// shape plus a verdict; the first clause that matches wins, and the list has
// a verdict for a shape that matches none. The evaluator has no numbers: the
// lists of an arch are data (ConvLayoutParams.h).
//
//===----------------------------------------------------------------------===//

#ifndef HIP_DIALECT_HIP_TRANSFORMS_WINOGRADGATE_H
#define HIP_DIALECT_HIP_TRANSFORMS_WINOGRADGATE_H

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace mlir::hip {

/// A conv as the rules see it: [N, inC, height, width] input, outC filters.
/// The batch is not part of a rule.
struct ConvShape {
  int64_t inC = 0;
  int64_t outC = 0;
  int64_t height = 0;
  int64_t width = 0;
};

/// The integer features a clause can bound.
enum class ConvFeature : uint8_t {
  InC,
  OutC,
  MinC,    // min(inC, outC)
  MaxC,    // max(inC, outC)
  Filter,  // inC * outC
  MinSide, // min(height, width)
  Pixels,  // height * width
  Tiles,   // ceil(height / 2) * ceil(width / 2), the 2x2 output tiles
  Odd,     // 1 when height or width is odd, else 0
  // The output tiles that the fp32 Winograd kernel computes, in percent of the
  // tiles of the image, rounded up: 100 without padding
  // (winogradF32PaddedTiles).
  F32TilePercent,
};

/// The 2x2 output tiles that the fp32 Winograd kernel computes for a conv of
/// this shape: its work groups take a fixed number of tiles from one list, and
/// the last group is filled up. The number follows from outC by the rule of the
/// kernel library (ConvLayoutParams.cpp).
int64_t winogradF32PaddedTiles(const ConvShape &shape);

inline int64_t convFeature(const ConvShape &shape, ConvFeature feature) {
  switch (feature) {
  case ConvFeature::InC:
    return shape.inC;
  case ConvFeature::OutC:
    return shape.outC;
  case ConvFeature::MinC:
    return std::min(shape.inC, shape.outC);
  case ConvFeature::MaxC:
    return std::max(shape.inC, shape.outC);
  case ConvFeature::Filter:
    return shape.inC * shape.outC;
  case ConvFeature::MinSide:
    return std::min(shape.height, shape.width);
  case ConvFeature::Pixels:
    return shape.height * shape.width;
  case ConvFeature::Tiles:
    return ((shape.height + 1) / 2) * ((shape.width + 1) / 2);
  case ConvFeature::Odd:
    return (shape.height % 2 != 0 || shape.width % 2 != 0) ? 1 : 0;
  case ConvFeature::F32TilePercent: {
    const int64_t tiles = convFeature(shape, ConvFeature::Tiles);
    return (100 * winogradF32PaddedTiles(shape) + tiles - 1) / tiles;
  }
  }
  return 0;
}

/// What a clause decides. A gate list gives Winograd, Direct or, in the list
/// of the channels-last layout only, AsChannelsFirst: the verdict of the
/// channels-first list. A load list gives ChannelsLast or ChannelsFirst.
enum class ClauseVerdict : uint8_t {
  Winograd,
  Direct,
  AsChannelsFirst,
  ChannelsLast,
  ChannelsFirst,
};

/// min <= feature <= max.
struct FeatureRange {
  ConvFeature feature;
  int64_t min;
  int64_t max;
};

inline FeatureRange atLeast(ConvFeature feature, int64_t min) {
  return {feature, min, std::numeric_limits<int64_t>::max()};
}
inline FeatureRange atMost(ConvFeature feature, int64_t max) {
  return {feature, std::numeric_limits<int64_t>::min(), max};
}
inline FeatureRange below(ConvFeature feature, int64_t bound) {
  return atMost(feature, bound - 1);
}
inline FeatureRange above(ConvFeature feature, int64_t bound) {
  return atLeast(feature, bound + 1);
}
inline FeatureRange within(ConvFeature feature, int64_t min, int64_t max) {
  return {feature, min, max};
}

/// Every range holds -> the verdict. No range: every shape.
struct Clause {
  std::vector<FeatureRange> ranges;
  ClauseVerdict verdict;
};

struct ClauseList {
  std::vector<Clause> clauses;
  /// The verdict of a shape that no clause matches.
  ClauseVerdict otherwise;
};

/// A list has at most this many clauses: a rule is made of bands, not of
/// single shapes.
constexpr unsigned kMaxClausesPerList = 12;

inline bool clauseMatches(const Clause &clause, const ConvShape &shape) {
  for (const FeatureRange &range : clause.ranges) {
    const int64_t value = convFeature(shape, range.feature);
    if (value < range.min || value > range.max)
      return false;
  }
  return true;
}

/// The verdict of the first clause that matches, else the list's.
inline ClauseVerdict evalClauseList(const ClauseList &list,
                                    const ConvShape &shape) {
  for (const Clause &clause : list.clauses)
    if (clauseMatches(clause, shape))
      return clause.verdict;
  return list.otherwise;
}

} // namespace mlir::hip

#endif // HIP_DIALECT_HIP_TRANSFORMS_WINOGRADGATE_H
