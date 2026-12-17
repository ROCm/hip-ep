/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The tile width (activation columns a tile) MMQ runs a product in: the
// autotune resolver's (autotune/kquant_mmq), from the measured table or its
// heuristic, unless the product names one.

#include "hip_custom_kernels.h"
#include "hip/kquant_abi.h"

#include "../autotune/kquant_mmq/kquant_mmq_autotune.h"
#include "kquant_mmq_launch.h"

#include <algorithm>
#include <iterator>

namespace kquant_mmq {
namespace {

constexpr bool resolverKnowsTheWidths() {
  if (std::size(kTileWidths) != hipdnn_ep::kKquantMmqTileWidthCount)
    return false;
  for (int i = 0; i < hipdnn_ep::kKquantMmqTileWidthCount; ++i)
    if (kTileWidths[i] != hipdnn_ep::kKquantMmqTileWidths[i])
      return false;
  return true;
}
static_assert(resolverKnowsTheWidths());

hipdnn_ep::KquantMmqRequest autotuneRequest(int format, const MmqProblem &p) {
  hipdnn_ep::KquantMmqRequest request;
  request.format = format;
  request.routed = p.idsDst ? 1 : 0;
  // A routed product's experts see Binomial(rows, 1 / experts) columns, not
  // their mean: where the mean plus a standard deviation still fits the
  // narrow tiles (32 columns), plan for that, so the width covers most
  // experts in one tile and each streams its weights once (a mean of 16
  // takes 32-column tiles, not 16 that four experts in ten need twice).
  // Wider means keep the table's width for the mean.
  int columns = p.idsDst ? p.columnsForTile : p.columns;
  if (p.idsDst && kquant_mmq::fastRouted(format)) {
    int spread = 0;
    while ((spread + 1) * (spread + 1) <= p.columnsForTile)
      ++spread;
    if (p.columnsForTile + spread <= 32)
      columns = p.columnsForTile + spread;
  }
  request.columns = columns;
  request.rows = p.upWeights ? 2 * p.rows : p.rows;
  request.k = p.rowLength;
  request.experts = p.idsDst ? p.channels : 1;
  for (int i = 0; i < hipdnn_ep::kKquantMmqTileWidthCount; ++i)
    request.tile_rows[i] = tileRows(format, kTileWidths[i]);
  return request;
}

} // namespace

int tileWidthOf(int format, const MmqProblem &p) {
  const hipdnn_ep::KquantMmqRequest request = autotuneRequest(format, p);
  if (p.tileWidth != 0)
    return hip_kquant_mmq_autotune_width_valid(&request, p.tileWidth)
               ? p.tileWidth
               : -1;
  hipdnn_ep::KquantMmqResult result;
  hip_kquant_mmq_autotune_resolve(&request, &result);
  return result.config.tile_width;
}

} // namespace kquant_mmq

extern "C" int hip_kquant_mmq_tile_rows(int format_id, int tile_width) {
  if (format_id < 0 || format_id > HIP_KQUANT_FORMAT_IQ1_M ||
      std::find(std::begin(kquant_mmq::kTileWidths),
                std::end(kquant_mmq::kTileWidths),
                tile_width) == std::end(kquant_mmq::kTileWidths))
    return 0;
  return kquant_mmq::tileRows(format_id, tile_width);
}
