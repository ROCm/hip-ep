/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- kquant_mmq_launch.h - MMQ tile launch (private) -------------===//
//
// Launches the MMQ tile kernel (kquant_mmq_device.h) for one weight
// format, in the tile width over activation rows the autotune table names
// (llama.cpp's choice on RDNA 3.5 where it has no entry). One translation
// unit per format group instantiates `launchMmqFormat`
// (kquant_mmq_<group>.hip) so the library builds in parallel.

#ifndef HIP_KQUANT_MMQ_LAUNCH_H
#define HIP_KQUANT_MMQ_LAUNCH_H

#include "kquant_mmq_device.h"

#include <cstdint>
#include <cstdio>

namespace kquant_mmq {

/// One MMQ product. Activations are Q8_1 in the MMQ layout: blocks of 128
/// values, `[sample][K / 128][column]`; the weights are shared across
/// samples.
struct MmqProblem {
  const void *weights = nullptr;
  const int *activation = nullptr;
  float *output = nullptr;
  int rows = 0;      // N, output features
  int K = 0;         // reduction length, a multiple of 256
  int rowLength = 0; // weight values per row
  int columns = 0;   // activation columns per sample (M)
  int samples = 1;
  int64_t activationSampleStride = 0; // ints
  int64_t outputSampleStride = 0;     // floats
  // Weight blocks from one sample's to the next: 0 (shared), or a product
  // split over K into samples, each its part of the rows.
  int64_t weightSampleStride = 0;
  // A mixture of experts' products: the columns sorted by expert, expert z's
  // [expertBounds[z], expertBounds[z + 1]), column c written to output row
  // idsDst[c]; `channels` experts `weightChannelStride` weight blocks apart.
  // The tile width is chosen for `columnsForTile` (the rows an expert sees on
  // average).
  const int32_t *idsDst = nullptr;
  const int32_t *expertBounds = nullptr;
  // With idsDst, the activation row column c reads: the activations are then
  // packed unsorted, each distinct row once (a gated product's tokens share
  // one row over their routes), `columns` rows apart a 128-value block.
  const int32_t *idsSrc = nullptr;
  // Room for the routed tiles' table: an entry per column tile of the grid.
  int32_t *tileTable = nullptr;
  // The tables an earlier step already listed for tiles of 16 and 32
  // columns (hip_kquant_mmq_moe_prepare's), when given.
  const int32_t *preparedTileTables[2] = {nullptr, nullptr};
  int channels = 1;
  int64_t weightChannelStride = 0;
  int columnsForTile = 0;
  // The tile width to run in; 0 leaves it to the autotune table.
  int tileWidth = 0;
  // A gated product: `weights` the gate's, these the up projection's (as
  // many rows), the output act(gate) * up by `gluActivation` (a
  // hip_kquant_glu_t).
  const void *upWeights = nullptr;
  int gluActivation = 0;
};

/// The candidate tile widths over activation columns: llama.cpp's on RDNA
/// 3.5 (its granularity: multiples of 16 from 48). A narrower tile that
/// still covers the columns in as few tiles computes fewer empty ones - 107
/// prompt rows take 112, not 128.
inline constexpr int kTileWidths[] = {16, 32, 48, 64, 80, 96, 112, 128};

template <int Format, int J, bool Checked, bool Glu = false>
int launchMmqTile(hipStream_t stream, const MmqProblem &p) {
  constexpr int threads = tileThreads(Format, J);
  if constexpr (threads == 0)
    return -1; // tileWidthOf never picks it
  else {
    constexpr int I = tileRows(Format, J);
    constexpr int qk = blockValues(Format);
    // The gathering and the pipelined narrow loaders address a tile's rows by
    // 32-bit byte offsets from its first row's blocks: refused when a tile's
    // span reaches 4 GiB (the other paths keep the base's loaders).
    if ((p.idsSrc != nullptr || (J <= 32 && activationSums(Format, J) == 0)) &&
        static_cast<int64_t>(I + 1) * (p.rowLength / qk) *
                static_cast<int64_t>(blockBytes(Format)) >=
            (int64_t{1} << 32))
      return -1;
    // A routed tile's table entry is (expert << 16) | tile in an int32_t,
    // negative ones marking no tile: experts 0..32767
    // (hip_kquant_mmq_moe_is_supported refuses more).
    if (p.idsDst && p.channels > 32768)
      return -1;
    constexpr size_t bytes = sharedBytes(Format, J);
    static bool limitRaised = false;
    if (!limitRaised) {
      if (hipFuncSetAttribute(
              reinterpret_cast<const void *>(&mmqKernel<Format, J, Checked, Glu>),
              hipFuncAttributeMaxDynamicSharedMemorySize,
              static_cast<int>(bytes)) != hipSuccess)
        return -1;
      limitRaised = true;
    }
    // A last tile past the matrix's rows reads its last row and writes none.
    // A gated tile covers I / 2 rows of each matrix.
    constexpr int tileWeightRows = Glu ? I / 2 : I;
    const unsigned gridX = static_cast<unsigned>(
        (p.rows + tileWeightRows - 1) / tileWeightRows);
    // A routed product's experts have at most this many column tiles in all.
    const unsigned columnTiles = static_cast<unsigned>(
        (p.columns + J - 1) / J + (p.idsDst ? p.channels : 0));
    const unsigned gridZ = static_cast<unsigned>(p.samples);
    const int32_t *tileTable = p.tileTable;
    if (J == 16 && p.preparedTileTables[0])
      tileTable = p.preparedTileTables[0];
    else if (J == 32 && p.preparedTileTables[1])
      tileTable = p.preparedTileTables[1];
    else if (p.idsDst)
      moeTileTableKernel<><<<1, kTileTableThreads, 0, stream>>>(
          p.expertBounds, p.channels, J, p.tileTable,
          static_cast<int>(columnTiles));
    mmqKernel<Format, J, Checked, Glu>
        <<<dim3(gridX, columnTiles, gridZ),
           dim3(kWarpSize, threads / kWarpSize), bytes, stream>>>(
            static_cast<const char *>(p.weights), p.activation, p.idsDst,
            p.expertBounds, tileTable, p.output, p.rows, p.columns, p.rowLength / qk,
            p.columns,
            p.rows, p.K / qk, p.channels,
            static_cast<int>(p.weightChannelStride),
            static_cast<int>(p.activationSampleStride),
            static_cast<int>(p.outputSampleStride),
            static_cast<const char *>(p.upWeights), p.gluActivation,
            static_cast<int>(p.weightSampleStride), p.idsSrc);
    return static_cast<int>(hipGetLastError());
  }
}

/// The tile for a matrix whose rows no row tile divides: llama.cpp's
/// fallback, its last row tile bounded (Checked), at one width.
constexpr int kBoundedTileWidth = 32;

/// The tile width the product runs in (kquant_mmq_plan.hip): the problem's
/// own when it sets one (-1 when that width does not run it), else the
/// autotune resolver's (autotune/kquant_mmq); 0 is the bounded tile. A gated
/// product is planned as one of twice the rows, which its tiles divide
/// where any does.
int tileWidthOf(int format, const MmqProblem &p);

/// A gated product's launch: it has no bounded tile.
template <int Format>
int launchMmqGluFormat(hipStream_t stream, const MmqProblem &p, int width) {
  switch (width) {
  case 16:
    return launchMmqTile<Format, 16, false, true>(stream, p);
  case 32:
    return launchMmqTile<Format, 32, false, true>(stream, p);
  case 48:
    return launchMmqTile<Format, 48, false, true>(stream, p);
  case 64:
    return launchMmqTile<Format, 64, false, true>(stream, p);
  case 80:
    return launchMmqTile<Format, 80, false, true>(stream, p);
  case 96:
    return launchMmqTile<Format, 96, false, true>(stream, p);
  case 112:
    return launchMmqTile<Format, 112, false, true>(stream, p);
  case 128:
    return launchMmqTile<Format, 128, false, true>(stream, p);
  default:
    return -1;
  }
}

template <int Format>
int launchMmqFormat(hipStream_t stream, const MmqProblem &p) {
  const int width = tileWidthOf(Format, p);
  if (width < 0)
    return -1;
  if (p.upWeights)
    return launchMmqGluFormat<Format>(stream, p, width);
  switch (width) {
  case 16:
    return launchMmqTile<Format, 16, false>(stream, p);
  case 32:
    return launchMmqTile<Format, 32, false>(stream, p);
  case 48:
    return launchMmqTile<Format, 48, false>(stream, p);
  case 64:
    return launchMmqTile<Format, 64, false>(stream, p);
  case 80:
    return launchMmqTile<Format, 80, false>(stream, p);
  case 96:
    return launchMmqTile<Format, 96, false>(stream, p);
  case 112:
    return launchMmqTile<Format, 112, false>(stream, p);
  case 128:
    return launchMmqTile<Format, 128, false>(stream, p);
  default:
    return launchMmqTile<Format, kBoundedTileWidth, true>(stream, p);
  }
}

/// Defined once per format group (kquant_mmq_<group>.hip).
int launchMmqKQuant(hipStream_t stream, int format, const MmqProblem &p);
int launchMmqSmallBlock(hipStream_t stream, int format, const MmqProblem &p);
int launchMmqIQuant(hipStream_t stream, int format, const MmqProblem &p);

} // namespace kquant_mmq

#endif // HIP_KQUANT_MMQ_LAUNCH_H
