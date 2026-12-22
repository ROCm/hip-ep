/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The tile kernel below is ported from llama.cpp's
// ggml/src/ggml-cuda/mmq.cuh (with mmq-load-tiles.cuh, mmq-vec-dot.cuh and
// the helpers they use from mma.cuh, vecdotq.cuh and common.cuh) at commit
// 1623d8ce47bc0bee9757068780c23ca7abd45160, and its RDNA 3.5 tile
// configurations from mmq-config-rdna3-5.cuh at commit 4dd6dd4b9. llama.cpp
// is Copyright (c) 2023-2026 The ggml authors and is distributed under the
// MIT License; see lib/Runtime/Kernels/licenses/llama.cpp/LICENSE.

//===- kquant_mmq_device.h - quantized matrix tiles (private) ------===//
//
// llama.cpp's quantized matrix product (MMQ) as it runs on RDNA 3.5: weights
// stay in their packed blocks, activations are Q8_1 in MMQ's layout, and each
// workgroup multiplies a tile of I weight rows by J activation rows with
// 8-bit WMMA, one 256-value reduction step at a time.
//
// The port keeps llama.cpp's arithmetic and tiles, so products match its HIP
// backend: a step's weights are unpacked into shared memory as 8-bit values
// with float (or half2 scale and minimum) scales per 16 or 32 values, the
// WMMA sums are scaled and accumulated in F32 in the same order. It covers
// every packed weight format but IQ1_M (which llama.cpp has no tiles for),
// Q2_K against D4 activations (a scale per 32 values) rather than llama.cpp's
// D2S6 (one per 64, with partial sums per 16), the sums per 16 values taken
// from the activation tile once it is in shared memory; and leaves out
// llama.cpp's other GPUs (DP4A, NVIDIA, CDNA and RDNA 4 paths) and its
// stream-k decomposition. A last row tile past the matrix's rows is bounded
// as llama.cpp's fallback tiles are.

#ifndef HIP_KQUANT_MMQ_DEVICE_H
#define HIP_KQUANT_MMQ_DEVICE_H

#include "hip/kquant_abi.h"
#include "hip/kquant_iquant_grids.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

// The tiles use RDNA 3.5's WMMA layout and tile configurations, and the
// launcher runs them on gfx1151 only. Device code is generated in the slices
// CMake builds with HIP_KQUANT_MMQ_DEVICE_ENABLED (gfx1151 and gfx11-generic,
// the two a gfx1151 loads), and the launcher checks the same flag: the target
// macros cannot decide it, as gfx11-generic defines none of RDNA 3.5's.
#if defined(__HIP_DEVICE_COMPILE__) && HIP_KQUANT_MMQ_DEVICE_ENABLED
#define HIP_KQUANT_MMQ_DEVICE 1
#endif

namespace kquant_mmq {

constexpr int kWarpSize = 32;
// Values of K one pass over the weights reduces (MMQ_ITER_K).
constexpr int kReductionStep = 256;
// 32-bit words of 8-bit values a tile row holds per half step
// (MMQ_TILE_NE_K): a step is two halves of 128 values.
constexpr int kTileWords = 32;
// An activation block: 128 values with their four scales (QK8_1_MMQ), and
// the 32-bit words of one in shared memory (MMQ_TILE_Y_K).
constexpr int kActivationBlockValues = 128;
constexpr int kActivationRowWords = kTileWords + 4;
constexpr int kMaxTileWidth = 128;
// The weight row tile is I = threads / 2 rows: each wave owns 16.
constexpr int kRowsPerWave = 16;

/// Activations in MMQ's layout: blocks of 128 values, `[K / 128][row]`, each
/// with a scale per 32 values (D4) or a binary16 scale and partial sum per
/// 32 values (DS4) in the first 16 bytes.
struct ActivationBlock {
  union {
    float d4[4];
    half2 ds4[4];
  };
  int8_t qs[kActivationBlockValues];
};
static_assert(sizeof(ActivationBlock) ==
                  kActivationBlockValues + 4 * sizeof(half2),
              "unexpected MMQ activation block size");
static_assert(sizeof(ActivationBlock) == 4 * HIP_Q8_1_BLOCK_SIZE,
              "an MMQ activation block is four Q8_1 blocks");

/// Values per weight block.
__host__ __device__ constexpr int blockValues(int format) {
  switch (format) {
  case HIP_KQUANT_FORMAT_Q8_0:
  case HIP_KQUANT_FORMAT_Q5_0:
  case HIP_KQUANT_FORMAT_Q5_1:
  case HIP_KQUANT_FORMAT_Q4_0:
  case HIP_KQUANT_FORMAT_Q4_1:
  case HIP_KQUANT_FORMAT_MXFP4:
  case HIP_KQUANT_FORMAT_IQ4_NL:
    return 32;
  default:
    return HIP_KQUANT_BLOCK_ELEMENTS;
  }
}

/// Whether the format's activations carry partial sums (DS4): those whose
/// blocks have a minimum or offset, and Q4_0, which llama.cpp gives the DS4
/// layout too (reading only its scales).
__host__ __device__ constexpr bool readsSums(int format) {
  return format == HIP_KQUANT_FORMAT_Q4_K ||
         format == HIP_KQUANT_FORMAT_Q5_K ||
         format == HIP_KQUANT_FORMAT_Q5_1 ||
         format == HIP_KQUANT_FORMAT_Q4_0 ||
         format == HIP_KQUANT_FORMAT_Q4_1 ||
         format == HIP_KQUANT_FORMAT_IQ1_S;
}

/// 32-bit words per weight row in the shared tile: 64 of 8-bit values, the
/// scales, and padding against bank conflicts (ggml_cuda_mmq_get_sram_stride).
__host__ __device__ constexpr int tileStride(int format) {
  switch (format) {
  case HIP_KQUANT_FORMAT_Q2_K:
    return 2 * kTileWords + kTileWords + 4; // a half2 scale, min per 16 values
  case HIP_KQUANT_FORMAT_Q3_K:
  case HIP_KQUANT_FORMAT_IQ2_XS:
  case HIP_KQUANT_FORMAT_IQ2_S:
    return 2 * kTileWords + kTileWords / 2 + 4; // a scale per 16 values
  case HIP_KQUANT_FORMAT_Q6_K:
    return 2 * kTileWords + 1 + kTileWords / 8 + 7; // d and 16 8-bit scales
  default:
    return 2 * kTileWords + 2 * kTileWords / 8 + 4; // a scale per 32 values
  }
}

/// Threads of the workgroup that multiplies `format` weights by a tile of
/// `J` activation rows, 0 if there is none: llama.cpp's RDNA 3.5
/// configurations (all at occupancy 2). Q4_0, Q4_K, Q5_K, Q6_K and Q8_0 take
/// the narrow 64-row tiles where they leave room for a second workgroup per
/// compute unit; Q2_K has no tiles wider than 80.
__host__ __device__ constexpr int tileThreads(int format, int J) {
  if (J != 16 && J != 32 && J != 48 && J != 64 && J != 80 && J != 96 &&
      J != 112 && J != 128)
    return 0;
  if (J <= 32)
    return tileThreads(format, 64) != 0 ? 128 : 0;
  switch (format) {
  case HIP_KQUANT_FORMAT_Q2_K:
    return J <= 80 ? 256 : 0;
  // Q8_0 keeps 128 threads at J = 128, where llama.cpp takes 256: a Llama
  // 3.2 3B Q8_0 prompt measured 15% faster so on gfx1151.
  case HIP_KQUANT_FORMAT_Q8_0:
  case HIP_KQUANT_FORMAT_Q4_0:
  case HIP_KQUANT_FORMAT_Q4_K:
    return J == 96 ? 256 : 128;
  case HIP_KQUANT_FORMAT_Q5_K:
    return J == 96 || J == 128 ? 256 : 128;
  case HIP_KQUANT_FORMAT_Q6_K:
    return J == 96 || J == 112 ? 256 : 128;
  case HIP_KQUANT_FORMAT_Q5_0:
  case HIP_KQUANT_FORMAT_Q5_1:
  case HIP_KQUANT_FORMAT_Q4_1:
  case HIP_KQUANT_FORMAT_Q3_K:
  case HIP_KQUANT_FORMAT_MXFP4:
  case HIP_KQUANT_FORMAT_IQ4_NL:
  case HIP_KQUANT_FORMAT_IQ4_XS:
  case HIP_KQUANT_FORMAT_IQ2_XS:
  case HIP_KQUANT_FORMAT_IQ2_XXS:
  case HIP_KQUANT_FORMAT_IQ2_S:
  case HIP_KQUANT_FORMAT_IQ3_XXS:
  case HIP_KQUANT_FORMAT_IQ3_S:
  case HIP_KQUANT_FORMAT_IQ1_S:
    return 256;
  default:
    return 0;
  }
}

/// Weight rows per tile.
__host__ __device__ constexpr int tileRows(int format, int J) { return tileThreads(format, J) / 2; }

__host__ __device__ constexpr size_t padTo(size_t value, size_t multiple) {
  return (value + multiple - 1) / multiple * multiple;
}

/// Activation sums per 16 values a format's tile keeps for its minimums, as
/// binary16 (as llama.cpp's D2S6 activations keep them): in F32 Q2_K's widest
/// tile would not fit in 64 KiB.
__host__ __device__ constexpr int activationSums(int format, int J) {
  return format == HIP_KQUANT_FORMAT_Q2_K ? J * kTileWords / 4 : 0;
}

/// Shared memory of one workgroup: the tile's output row ids, its activation
/// rows (padded to whole passes of the workgroup's copy), weight rows and
/// activation sums.
__host__ __device__ constexpr size_t sharedBytes(int format, int J) {
  return J * sizeof(int) +
         padTo(J * sizeof(ActivationBlock),
               tileThreads(format, J) * sizeof(int)) +
         tileRows(format, J) * tileStride(format) * sizeof(int) +
         activationSums(format, J) * sizeof(__half);
}

// Lookup tables, in global memory as llama.cpp keeps them.
alignas(4) static const __device__ int8_t kIq4NlValues[16] = {
    HIP_KQUANT_IQ4_NL_VALUES};
// MXFP4's E2M1 codes, doubled.
alignas(4) static const __device__ int8_t kMxfp4Values[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
static const __device__ uint64_t kIq2XxsGrid[256] = {HIP_KQUANT_IQ2_XXS_GRID};
static const __device__ uint64_t kIq2XsGrid[512] = {HIP_KQUANT_IQ2_XS_GRID};
static const __device__ uint64_t kIq2SGrid[1024] = {HIP_KQUANT_IQ2_S_GRID};
static const __device__ uint32_t kIq3XxsGrid[256] = {HIP_KQUANT_IQ3_XXS_GRID};
static const __device__ uint32_t kIq3SGrid[512] = {HIP_KQUANT_IQ3_S_GRID};

/// IQ1_S's grid with each value plus one in a nibble: byte b holds values b
/// and b + 4 (llama.cpp's iq1s_grid_gpu).
struct Iq1SPackedGrid {
  uint32_t points[2048];
};
constexpr uint64_t kIq1SGridValues[2048] = {HIP_KQUANT_IQ1_S_GRID};
// Explicitly host and device: the Windows kernel build passes
// -fno-cuda-host-device-constexpr, and a __device__ initializer calls it.
__host__ __device__ constexpr Iq1SPackedGrid packIq1SGrid() {
  Iq1SPackedGrid grid{};
  for (int point = 0; point < 2048; ++point) {
    uint32_t packed = 0;
    for (int byte = 0; byte < 4; ++byte) {
      const int low =
          static_cast<int8_t>(kIq1SGridValues[point] >> (8 * byte)) + 1;
      const int high =
          static_cast<int8_t>(kIq1SGridValues[point] >> (8 * (byte + 4))) + 1;
      packed |= static_cast<uint32_t>(low | high << 4) << (8 * byte);
    }
    grid.points[point] = packed;
  }
  return grid;
}
static const __device__ Iq1SPackedGrid kIq1SGrid = packIq1SGrid();

// Helpers (vecdotq.cuh, common.cuh, vendors/hip.h).

/// The 32-bit word `index` of 1-, 2- or 4-byte aligned data.
__device__ __forceinline__ int wordOf1(const void *x, int index) {
  const uint8_t *bytes = static_cast<const uint8_t *>(x);
  int word = bytes[4 * index + 0] << 0;
  word |= bytes[4 * index + 1] << 8;
  word |= bytes[4 * index + 2] << 16;
  word |= bytes[4 * index + 3] << 24;
  return word;
}

__device__ __forceinline__ int wordOf2(const void *x, int index) {
  const uint16_t *halves = static_cast<const uint16_t *>(x);
  int word = halves[2 * index + 0] << 0;
  word |= halves[2 * index + 1] << 16;
  return word;
}

__device__ __forceinline__ int wordOf4(const void *x, int index) {
  return static_cast<const int *>(x)[index];
}

__device__ __forceinline__ float halfToFloat(uint16_t bits) {
  __half_raw raw;
  raw.x = bits;
  return __half2float(__half(raw));
}

/// Two adjacent binary16 fields read as one pair.
__device__ __forceinline__ half2 halfPair(const uint16_t *first) {
  return *reinterpret_cast<const half2 *>(first);
}

/// Bytewise a - b, wrapping.
__device__ __forceinline__ int subtractBytes(int a, int b) {
  const unsigned aLarge = a | 0x80808080;
  const unsigned bSmall = b & 0x7f7f7f7f;
  const unsigned lowBits = aLarge - bSmall;
  const unsigned flipHighBit = (a ^ ~b) & 0x80808080;
  return lowBits ^ flipHighBit;
}

/// 0xff in each byte where a and b differ, 0 elsewhere.
__device__ __forceinline__ unsigned bytesDiffer(unsigned a, unsigned b) {
  const unsigned x = a ^ b;
  const unsigned lowBits = ((x & 0x7f7f7f7f) + 0x7f7f7f7f) & 0x80808080;
  const unsigned highBit = x & 0x80808080;
  return ((lowBits | highBit) >> 7) * 0xff;
}

/// The eight signs a seven-bit index stands for (its parity is the eighth),
/// in every byte.
__device__ __forceinline__ uint32_t unpackSigns(uint8_t v) {
  const uint32_t parity = __popc(v) & 1;
  const uint32_t signs = v ^ parity << 7;
  return signs * 0x01010101;
}

/// The table entries the eight 4-bit indices of `q4` select: the even
/// indices' in x, the odd ones' in y.
__device__ __forceinline__ int2 lookup16(int q4, const int8_t *table) {
  const uint32_t *values = reinterpret_cast<const uint32_t *>(table);
  const uint32_t even = q4;
  const uint32_t odd = q4 >> 4;
  const uint32_t evenLow =
      __builtin_amdgcn_perm(values[1], values[0], even & 0x07070707);
  const uint32_t oddLow =
      __builtin_amdgcn_perm(values[1], values[0], odd & 0x07070707);
  const uint32_t evenHigh =
      __builtin_amdgcn_perm(values[3], values[2], even & 0x07070707);
  const uint32_t oddHigh =
      __builtin_amdgcn_perm(values[3], values[2], odd & 0x07070707);
  const uint32_t evenSelect = 0x03020100 | ((even & 0x08080808) >> 1);
  const uint32_t oddSelect = 0x03020100 | ((odd & 0x08080808) >> 1);
  return make_int2(__builtin_amdgcn_perm(evenHigh, evenLow, evenSelect),
                   __builtin_amdgcn_perm(oddHigh, oddLow, oddSelect));
}

/// An E8M0 exponent as a float (the smallest is a subnormal).
__device__ __forceinline__ float e8m0ToFloat(uint8_t x) {
  const uint32_t bits = x == 0 ? 0x00400000 : static_cast<uint32_t>(x) << 23;
  float result;
  __builtin_memcpy(&result, &bits, sizeof(result));
  return result;
}

// RDNA 3 WMMA fragments (mma.cuh). An operand fragment of 16 rows by W
// 32-bit words of 8-bit values: each lane holds all of row lane % 16 (both
// halves of the wave hold the same rows). The 16 x 16 result: lane holds
// column lane % 16 of rows 2 * l + lane / 16.

template <int Words> struct Operand {
  int x[Words];
};

/// Row `lane % 16` of a 16-row operand from `stride`-word rows.
template <int Words>
__device__ __forceinline__ void loadOperand(Operand<Words> &t, const int *rows,
                                            int stride) {
  const int *row = rows + (threadIdx.x % 16) * stride;
  if constexpr (Words == 8) {
    *reinterpret_cast<int4 *>(t.x + 0) =
        *reinterpret_cast<const int4 *>(row + 0);
    *reinterpret_cast<int4 *>(t.x + 4) =
        *reinterpret_cast<const int4 *>(row + 4);
  } else {
    static_assert(Words == 4, "operands are 16 or 32 values wide");
    *reinterpret_cast<int2 *>(t.x + 0) =
        *reinterpret_cast<const int2 *>(row + 0);
    *reinterpret_cast<int2 *>(t.x + 2) =
        *reinterpret_cast<const int2 *>(row + 2);
  }
}

struct Result {
  int x[8] = {0};
  /// The weight row (i) and activation row (j) of element l.
  static __device__ __forceinline__ int row(int l) {
    return 2 * l + threadIdx.x / 16;
  }
  static __device__ __forceinline__ int column() { return threadIdx.x % 16; }
};

/// D = A B^T over 32 (two WMMAs) or 16 values of K.
template <int Words>
__device__ __forceinline__ void multiply(Result &d, const Operand<Words> &a,
                                         const Operand<Words> &b) {
#if defined(HIP_KQUANT_MMQ_DEVICE)
  using int32x8 = __attribute__((__vector_size__(8 * sizeof(int)))) int;
  using int32x4 = __attribute__((__vector_size__(4 * sizeof(int)))) int;
  int32x8 *acc = reinterpret_cast<int32x8 *>(d.x);
  const int32x4 *aVec = reinterpret_cast<const int32x4 *>(a.x);
  const int32x4 *bVec = reinterpret_cast<const int32x4 *>(b.x);
  if constexpr (Words == 8) {
    acc[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, aVec[0], true,
                                                        bVec[0], acc[0], true);
    acc[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, aVec[1], true,
                                                        bVec[1], acc[0], true);
  } else {
    acc[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, aVec[0], true,
                                                        bVec[0], acc[0], false);
  }
#endif
}

/// A tile row a loader reads: with `Checked` (a last tile past the matrix's
/// rows), at most `iMax`, as llama.cpp's fallback tiles read.
template <bool Checked> __device__ __forceinline__ int rowOf(int i, int iMax) {
  return Checked ? min(i, iMax) : i;
}

// Weight tile loads (mmq-load-tiles.cuh): one 256-value step of rows
// [0, I) from block `block0` of row 0, rows `rowBlocks` blocks apart, into
// `tile` (`Stride` words per row: 64 words of 8-bit values, then scales).
// With `Checked`, rows past `iMax` (a last tile past the matrix's rows) read
// row iMax, as llama.cpp's fallback tiles do; their products are not
// written.

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadQ4Zero(const char *__restrict__ x,
                                           int *__restrict__ tile, int block0,
                                           int rowBlocks, int iMax) {
  using Block = hip_kquant_q4_0_block_t;
  int *qs = tile;
  float *df = reinterpret_cast<float *>(qs + 2 * kTileWords);
  const int kbx = threadIdx.x / 4;
  const int kqsx = threadIdx.x % 4;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps) {
    const int i = rowOf<Checked>(i0 + threadIdx.y, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks + kbx;
    const int q = wordOf2(bxi->qs, kqsx);
    qs[i * Stride + kbx * 8 + kqsx + 0] =
        subtractBytes((q >> 0) & 0x0F0F0F0F, 0x08080808);
    qs[i * Stride + kbx * 8 + kqsx + 4] =
        subtractBytes((q >> 4) & 0x0F0F0F0F, 0x08080808);
  }

  const int kbxd = threadIdx.x % 8;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * 4) {
    const int i = rowOf<Checked>(i0 + threadIdx.y * 4 + threadIdx.x / 8, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks + kbxd;
    df[i * Stride + kbxd] = halfToFloat(bxi->d);
  }
}

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadQ4One(const char *__restrict__ x,
                                          int *__restrict__ tile, int block0,
                                          int rowBlocks, int iMax) {
  using Block = hip_kquant_q4_1_block_t;
  int *qs = tile;
  half2 *dm = reinterpret_cast<half2 *>(qs + 2 * kTileWords);
  const int kbx = threadIdx.x / 4;
  const int kqsx = threadIdx.x % 4;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps) {
    const int i = rowOf<Checked>(i0 + threadIdx.y, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks + kbx;
    const int q = wordOf4(bxi->qs, kqsx);
    qs[i * Stride + kbx * 8 + kqsx + 0] = (q >> 0) & 0x0F0F0F0F;
    qs[i * Stride + kbx * 8 + kqsx + 4] = (q >> 4) & 0x0F0F0F0F;
  }

  const int kbxd = threadIdx.x % 8;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * 4) {
    const int i = rowOf<Checked>(i0 + threadIdx.y * 4 + threadIdx.x / 8, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks + kbxd;
    dm[i * Stride + kbxd] = halfPair(&bxi->d);
  }
}

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadQ5Zero(const char *__restrict__ x,
                                           int *__restrict__ tile, int block0,
                                           int rowBlocks, int iMax) {
  using Block = hip_kquant_q5_0_block_t;
  int *qs = tile;
  float *df = reinterpret_cast<float *>(qs + 2 * kTileWords);
  const int kbx = threadIdx.x / 4;
  const int kqsx = threadIdx.x % 4;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps) {
    const int i = rowOf<Checked>(i0 + threadIdx.y, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks + kbx;
    const int ql = wordOf2(bxi->qs, kqsx);
    const int qh = wordOf2(bxi->qh, 0) >> (4 * kqsx);

    int qs0 = (ql >> 0) & 0x0F0F0F0F;
    qs0 |= (qh << 4) & 0x00000010;
    qs0 |= (qh << 11) & 0x00001000;
    qs0 |= (qh << 18) & 0x00100000;
    qs0 |= (qh << 25) & 0x10000000;
    qs0 = subtractBytes(qs0, 0x10101010);

    int qs1 = (ql >> 4) & 0x0F0F0F0F;
    qs1 |= (qh >> 12) & 0x00000010;
    qs1 |= (qh >> 5) & 0x00001000;
    qs1 |= (qh << 2) & 0x00100000;
    qs1 |= (qh << 9) & 0x10000000;
    qs1 = subtractBytes(qs1, 0x10101010);

    qs[i * Stride + kbx * 8 + kqsx + 0] = qs0;
    qs[i * Stride + kbx * 8 + kqsx + 4] = qs1;
  }

  const int kbxd = threadIdx.x % 8;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * 4) {
    const int i = rowOf<Checked>(i0 + threadIdx.y * 4 + threadIdx.x / 8, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks + kbxd;
    df[i * Stride + kbxd] = halfToFloat(bxi->d);
  }
}

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadQ5One(const char *__restrict__ x,
                                          int *__restrict__ tile, int block0,
                                          int rowBlocks, int iMax) {
  using Block = hip_kquant_q5_1_block_t;
  int *qs = tile;
  half2 *dm = reinterpret_cast<half2 *>(qs + 2 * kTileWords);
  const int kbx = threadIdx.x / 4;
  const int kqsx = threadIdx.x % 4;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps) {
    const int i = rowOf<Checked>(i0 + threadIdx.y, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks + kbx;
    const int ql = wordOf4(bxi->qs, kqsx);
    const int qh = wordOf4(bxi->qh, 0) >> (4 * kqsx);

    int qs0 = (ql >> 0) & 0x0F0F0F0F;
    qs0 |= (qh << 4) & 0x00000010;
    qs0 |= (qh << 11) & 0x00001000;
    qs0 |= (qh << 18) & 0x00100000;
    qs0 |= (qh << 25) & 0x10000000;

    int qs1 = (ql >> 4) & 0x0F0F0F0F;
    qs1 |= (qh >> 12) & 0x00000010;
    qs1 |= (qh >> 5) & 0x00001000;
    qs1 |= (qh << 2) & 0x00100000;
    qs1 |= (qh << 9) & 0x10000000;

    qs[i * Stride + kbx * 8 + kqsx + 0] = qs0;
    qs[i * Stride + kbx * 8 + kqsx + 4] = qs1;
  }

  const int kbxd = threadIdx.x % 8;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * 4) {
    const int i = rowOf<Checked>(i0 + threadIdx.y * 4 + threadIdx.x / 8, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks + kbxd;
    dm[i * Stride + kbxd] = halfPair(&bxi->d);
  }
}

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadQ8Zero(const char *__restrict__ x,
                                           int *__restrict__ tile, int block0,
                                           int rowBlocks, int iMax) {
  using Block = hip_kquant_q8_0_block_t;
  int *qs = tile;
  float *df = reinterpret_cast<float *>(tile + 2 * kTileWords);
  const int kbx = threadIdx.x / 8;
  const int kqsx = threadIdx.x % 8;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps) {
    const int i = rowOf<Checked>(i0 + threadIdx.y, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks + kbx;
    qs[i * Stride + 0 + threadIdx.x] = wordOf2(bxi[0].qs, kqsx);
    qs[i * Stride + kTileWords + threadIdx.x] = wordOf2(bxi[4].qs, kqsx);
  }

  const int kbxd = threadIdx.x % 8;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * 4) {
    const int i = rowOf<Checked>(i0 + threadIdx.y * 4 + threadIdx.x / 8, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks + kbxd;
    df[i * Stride + kbxd] = halfToFloat(bxi->d);
  }
}

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadQ2K(const char *__restrict__ x,
                                        int *__restrict__ tile, int block0,
                                        int rowBlocks, int iMax) {
  using Block = hip_kquant_q2_k_block_t;
  int *qs = tile;
  half2 *dm = reinterpret_cast<half2 *>(qs + 2 * kTileWords);
  const int kqsx = threadIdx.x % 16;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += 2 * Warps) {
    const int i = rowOf<Checked>(i0 + threadIdx.y * 2 + threadIdx.x / 16, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
    const int low = wordOf2(bxi->qs, kqsx);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int k = (kqsx / 8) * 32 + l * 8 + kqsx % 8;
      qs[i * Stride + k] = (low >> (2 * l)) & 0x03030303;
    }
    const int scaleMin = bxi->scales[kqsx];
    dm[i * Stride + kqsx] = __hmul2(
        halfPair(&bxi->d), __floats2half2_rn(scaleMin & 0x0F, scaleMin >> 4));
  }
}

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadQ3K(const char *__restrict__ x,
                                        int *__restrict__ tile, int block0,
                                        int rowBlocks, int iMax) {
  using Block = hip_kquant_q3_k_block_t;
  int *qs = tile;
  float *df = reinterpret_cast<float *>(qs + 2 * kTileWords);
  const int kqsx = threadIdx.x % 16;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += 2 * Warps) {
    const int i = rowOf<Checked>(i0 + threadIdx.y * 2 + threadIdx.x / 16, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
    const int low = wordOf2(bxi->qs, kqsx);
    const int high = wordOf2(bxi->hmask, kqsx % 8) >> (4 * (kqsx / 8));
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int k = (kqsx / 8) * 32 + l * 8 + kqsx % 8;
      const int lowK = (low >> (2 * l)) & 0x03030303;
      const int highK = ((high >> l) << 2) & 0x04040404;
      qs[i * Stride + k] = subtractBytes(lowK | highK, 0x04040404);
    }
  }

#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * 8) {
    const int i = rowOf<Checked>(i0 + threadIdx.y * 8 + threadIdx.x / 4, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
    const int ksc = threadIdx.x % 4;
    const int scLow =
        (wordOf2(bxi->scales, ksc % 2) >> (4 * (ksc / 2))) & 0x0F0F0F0F;
    const int scHigh =
        ((wordOf2(bxi->scales, 2) >> (2 * ksc)) << 4) & 0x30303030;
    const int sc = subtractBytes(scLow | scHigh, 0x20202020);
    const int8_t *sc8 = reinterpret_cast<const int8_t *>(&sc);
    const float d = halfToFloat(bxi->d);
#pragma unroll
    for (int l = 0; l < int(sizeof(int)); ++l)
      df[i * Stride + sizeof(int) * ksc + l] = d * sc8[l];
  }
}

/// Four 6-bit Q4_K/Q5_K scales (ksc 0, 1) or minimums (ksc 2, 3), one per
/// byte.
__device__ __forceinline__ int unpackScalesQ45K(const int *scales, int ksc) {
  return ((scales[(ksc % 2) + (ksc != 0)] >> (4 * (ksc & (ksc / 2)))) &
          0x0F0F0F0F) |
         ((scales[ksc / 2] >> (2 * (ksc % 2))) & 0x30303030);
}

/// The scale and negated minimum of each 32 values of a Q4_K/Q5_K row.
template <typename Block, int I, int Warps, int Stride, bool Checked,
          bool Bounded>
__device__ __forceinline__ void loadScalesQ45K(const char *__restrict__ x,
                                               half2 *__restrict__ dm,
                                               int block0, int rowBlocks,
                                               int iMax) {
  constexpr int rowsPerWarp = kWarpSize / 2;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * rowsPerWarp) {
    // As in llama.cpp, Q4_K bounds the row and Q5_K wraps it; with I a
    // multiple of Warps * 16 neither changes it.
    int i = i0 + threadIdx.y * rowsPerWarp + threadIdx.x / 2;
    if constexpr (!Checked)
      i %= I;
    i = rowOf<Bounded>(i, iMax);
    if (!Checked || i < I) {
      const Block *bxi =
          reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
      const int *scales = reinterpret_cast<const int *>(bxi->scales);
      const int ksc = threadIdx.x % 2;
      const int sc32 = unpackScalesQ45K(scales, ksc + 0);
      const int m32 = unpackScalesQ45K(scales, ksc + 2);
      const uint8_t *sc8 = reinterpret_cast<const uint8_t *>(&sc32);
      const uint8_t *m8 = reinterpret_cast<const uint8_t *>(&m32);
      const half2 blockDm = halfPair(&bxi->d) * make_half2(1.0f, -1.0f);
#pragma unroll
      for (int l = 0; l < int(sizeof(int)); ++l)
        dm[i * Stride + sizeof(int) * ksc + l] =
            blockDm * make_half2(sc8[l], m8[l]);
    }
  }
}

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadQ4K(const char *__restrict__ x,
                                        int *__restrict__ tile, int block0,
                                        int rowBlocks, int iMax) {
  using Block = hip_kquant_q4_k_block_t;
  int *qs = tile;
  half2 *dm = reinterpret_cast<half2 *>(qs + 2 * kTileWords);
  const int txi = threadIdx.x;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps) {
    const int i = rowOf<Checked>(i0 + threadIdx.y, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
    const int qs0 = wordOf4(bxi->qs, txi);
    qs[i * Stride + 16 * (txi / 8) + txi % 8 + 0] = (qs0 >> 0) & 0x0F0F0F0F;
    qs[i * Stride + 16 * (txi / 8) + txi % 8 + 8] = (qs0 >> 4) & 0x0F0F0F0F;
  }
  loadScalesQ45K<Block, I, Warps, Stride, true, Checked>(x, dm, block0, rowBlocks,
                                                iMax);
}

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadQ5K(const char *__restrict__ x,
                                        int *__restrict__ tile, int block0,
                                        int rowBlocks, int iMax) {
  using Block = hip_kquant_q5_k_block_t;
  int *qs = tile;
  half2 *dm = reinterpret_cast<half2 *>(qs + 2 * kTileWords);
  const int txi = threadIdx.x;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps) {
    const int i = rowOf<Checked>(i0 + threadIdx.y, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
    const int ky = 2 * txi;
    const int ql = wordOf4(bxi->qs, txi);
    const int ql0 = (ql >> 0) & 0x0F0F0F0F;
    const int ql1 = (ql >> 4) & 0x0F0F0F0F;
    const int qh = wordOf4(bxi->qh, txi % 8);
    const int qh0 = ((qh >> (2 * (txi / 8) + 0)) << 4) & 0x10101010;
    const int qh1 = ((qh >> (2 * (txi / 8) + 1)) << 4) & 0x10101010;
    const int kq0 = ky - ky % 16 + txi % 8 + 0;
    const int kq1 = ky - ky % 16 + txi % 8 + 8;
    qs[i * Stride + kq0] = ql0 | qh0;
    qs[i * Stride + kq1] = ql1 | qh1;
  }
  loadScalesQ45K<Block, I, Warps, Stride, false, Checked>(x, dm, block0, rowBlocks,
                                                 iMax);
}

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadQ6K(const char *__restrict__ x,
                                        int *__restrict__ tile, int block0,
                                        int rowBlocks, int iMax) {
  using Block = hip_kquant_q6_k_block_t;
  int *qs = tile;
  float *df = reinterpret_cast<float *>(qs + 2 * kTileWords);
  int *sc = reinterpret_cast<int *>(df + 1);
  const int txi = threadIdx.x;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps) {
    const int i = rowOf<Checked>(i0 + threadIdx.y, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
    const int ql = wordOf2(bxi->ql, txi);
    const int ql0 = (ql >> 0) & 0x0F0F0F0F;
    const int ql1 = (ql >> 4) & 0x0F0F0F0F;
    const int qh = wordOf2(bxi->qh, 8 * (txi / 16) + txi % 8);
    const int qh0 = ((qh >> ((txi & 0x08) >> 2)) << 4) & 0x30303030;
    const int qh1 = (qh >> ((txi & 0x08) >> 2)) & 0x30303030;
    const int kq0 = 2 * txi - txi % 16 + 0;
    const int kq1 = 2 * txi - txi % 16 + 16;
    qs[i * Stride + kq0] = subtractBytes(ql0 | qh0, 0x20202020);
    qs[i * Stride + kq1] = subtractBytes(ql1 | qh1, 0x20202020);
  }

#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * kWarpSize) {
    const int i = rowOf<Checked>((i0 + threadIdx.y * kWarpSize + threadIdx.x) % I, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
    df[i * Stride] = halfToFloat(bxi->d);
  }

#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * 8) {
    const int i = rowOf<Checked>((i0 + threadIdx.y * 8 + threadIdx.x / 4) % I, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
    sc[i * Stride + threadIdx.x % 4] = wordOf2(bxi->scales, threadIdx.x % 4);
  }
}

/// Eight values of an I-quant grid point with their signs applied: the low
/// four in x, the high four in y.
__device__ __forceinline__ int2 signedPoint(uint2 point, uint32_t signs) {
  const int signs0 = bytesDiffer(signs & 0x08040201, 0);
  const int signs1 = bytesDiffer(signs & 0x80402010, 0);
  return make_int2(subtractBytes(point.x ^ signs0, signs0),
                   subtractBytes(point.y ^ signs1, signs1));
}

/// As signedPoint, for eight sign bits stored outright.
__device__ __forceinline__ int2 signedPointBits(int x, int y, uint8_t signs) {
  const int signs0 = bytesDiffer(
      ((signs & 0x03) << 7) | ((signs & 0x0C) << 21), 0x00000000);
  const int signs1 = bytesDiffer(
      ((signs & 0x30) << 3) | ((signs & 0xC0) << 17), 0x00000000);
  return make_int2(subtractBytes(x ^ signs0, signs0),
                   subtractBytes(y ^ signs1, signs1));
}

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadIq2Xxs(const char *__restrict__ x,
                                           int *__restrict__ tile, int block0,
                                           int rowBlocks, int iMax) {
  using Block = hip_kquant_iq2_xxs_block_t;
  int *qs = tile;
  float *df = reinterpret_cast<float *>(qs + 2 * kTileWords);
  const int kqsx = threadIdx.x % 8;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * 4) {
    const int i = rowOf<Checked>(i0 + threadIdx.y * 4 + threadIdx.x / 8, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
    const int q2 = wordOf2(bxi->qs, 2 * kqsx + 0);
    const uint8_t *aux8 = reinterpret_cast<const uint8_t *>(&q2);
    const uint32_t aux32 = wordOf2(bxi->qs, 2 * kqsx + 1);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint2 point = reinterpret_cast<const uint2 *>(kIq2XxsGrid)[aux8[l]];
      const int2 values = signedPoint(point, unpackSigns(aux32 >> (7 * l)));
      qs[i * Stride + 8 * kqsx + (2 * l + 0)] = values.x;
      qs[i * Stride + 8 * kqsx + (2 * l + 1)] = values.y;
    }
    const int ls = aux32 >> 27 | 1;
    const float d = halfToFloat(bxi->d);
    df[i * Stride + kqsx] = d * ls / 8;
  }
}

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadIq2Xs(const char *__restrict__ x,
                                          int *__restrict__ tile, int block0,
                                          int rowBlocks, int iMax) {
  using Block = hip_kquant_iq2_xs_block_t;
  int *qs = tile;
  float *df = reinterpret_cast<float *>(qs + 2 * kTileWords);
  const int kqsx = threadIdx.x % 8;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * 4) {
    const int i = rowOf<Checked>(i0 + threadIdx.y * 4 + threadIdx.x / 8, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
    const int2 q2Packed = make_int2(wordOf2(bxi->qs, 2 * kqsx + 0),
                                    wordOf2(bxi->qs, 2 * kqsx + 1));
    const uint16_t *q2 = reinterpret_cast<const uint16_t *>(&q2Packed);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint2 point =
          reinterpret_cast<const uint2 *>(kIq2XsGrid)[q2[l] & 0x1FF];
      const int2 values = signedPoint(point, unpackSigns(q2[l] >> 9));
      qs[i * Stride + 8 * kqsx + (2 * l + 0)] = values.x;
      qs[i * Stride + 8 * kqsx + (2 * l + 1)] = values.y;
    }
    const int ls = bxi->scales[kqsx];
    const float d = halfToFloat(bxi->d);
    df[i * Stride + 2 * kqsx + 0] = ((ls & 0x0F) * d + d / 2) / 4;
    df[i * Stride + 2 * kqsx + 1] = ((ls >> 4) * d + d / 2) / 4;
  }
}

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadIq2S(const char *__restrict__ x,
                                         int *__restrict__ tile, int block0,
                                         int rowBlocks, int iMax) {
  using Block = hip_kquant_iq2_s_block_t;
  int *qs = tile;
  float *df = reinterpret_cast<float *>(qs + 2 * kTileWords);
  const int kqsx = threadIdx.x % 8;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * 4) {
    const int i = rowOf<Checked>(i0 + threadIdx.y * 4 + threadIdx.x / 8, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
    const int qsPacked = wordOf2(bxi->qs, kqsx);
    const uint8_t *q = reinterpret_cast<const uint8_t *>(&qsPacked);
    const int qh = bxi->qh[kqsx];
    const int signsPacked =
        wordOf2(bxi->qs, HIP_KQUANT_BLOCK_ELEMENTS / 32 + kqsx);
    const uint8_t *signs = reinterpret_cast<const uint8_t *>(&signsPacked);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int *point = reinterpret_cast<const int *>(
          kIq2SGrid + (q[l] | ((qh << (8 - 2 * l)) & 0x300)));
      const int2 values = signedPointBits(point[0], point[1], signs[l]);
      qs[i * Stride + 8 * kqsx + (2 * l + 0)] = values.x;
      qs[i * Stride + 8 * kqsx + (2 * l + 1)] = values.y;
    }
    const int ls = bxi->scales[kqsx];
    const float d = halfToFloat(bxi->d);
    df[i * Stride + 2 * kqsx + 0] = ((ls & 0x0F) * d + d / 2) / 4;
    df[i * Stride + 2 * kqsx + 1] = ((ls >> 4) * d + d / 2) / 4;
  }
}

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadIq3Xxs(const char *__restrict__ x,
                                           int *__restrict__ tile, int block0,
                                           int rowBlocks, int iMax) {
  using Block = hip_kquant_iq3_xxs_block_t;
  int *qs = tile;
  float *df = reinterpret_cast<float *>(qs + 2 * kTileWords);
  const int kqsx = threadIdx.x % 8;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * 4) {
    const int i = rowOf<Checked>(i0 + threadIdx.y * 4 + threadIdx.x / 8, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
    const int2 q3Packed = make_int2(wordOf2(bxi->qs, 2 * kqsx + 0),
                                    wordOf2(bxi->qs, 2 * kqsx + 1));
    const uint8_t *q3 = reinterpret_cast<const uint8_t *>(&q3Packed);
    const uint32_t aux32 =
        wordOf2(bxi->qs, HIP_KQUANT_BLOCK_ELEMENTS / 16 + kqsx);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const uint2 point = make_uint2(kIq3XxsGrid[q3[2 * l + 0]],
                                     kIq3XxsGrid[q3[2 * l + 1]]);
      const int2 values = signedPoint(point, unpackSigns(aux32 >> (7 * l)));
      qs[i * Stride + 8 * kqsx + (2 * l + 0)] = values.x;
      qs[i * Stride + 8 * kqsx + (2 * l + 1)] = values.y;
    }
    const int ls = aux32 >> 28;
    const float d = halfToFloat(bxi->d);
    df[i * Stride + kqsx] = (ls * d + d / 2) / 2;
  }
}

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadIq3S(const char *__restrict__ x,
                                         int *__restrict__ tile, int block0,
                                         int rowBlocks, int iMax) {
  using Block = hip_kquant_iq3_s_block_t;
  int *qs = tile;
  float *df = reinterpret_cast<float *>(qs + 2 * kTileWords);
  const int kqsx = threadIdx.x % 8;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * 4) {
    const int i = rowOf<Checked>(i0 + threadIdx.y * 4 + threadIdx.x / 8, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
    const int2 qsPacked = make_int2(wordOf2(bxi->qs, 2 * kqsx + 0),
                                    wordOf2(bxi->qs, 2 * kqsx + 1));
    const uint8_t *q = reinterpret_cast<const uint8_t *>(&qsPacked);
    const int qh = bxi->qh[kqsx];
    const int signsPacked = wordOf2(bxi->signs, kqsx);
    const uint8_t *signs = reinterpret_cast<const uint8_t *>(&signsPacked);
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int2 values = signedPointBits(
          kIq3SGrid[q[2 * l + 0] | ((qh << (8 - 2 * l)) & 0x100)],
          kIq3SGrid[q[2 * l + 1] | ((qh << (7 - 2 * l)) & 0x100)], signs[l]);
      qs[i * Stride + 8 * kqsx + (2 * l + 0)] = values.x;
      qs[i * Stride + 8 * kqsx + (2 * l + 1)] = values.y;
    }
    const int ls =
        1 + 2 * ((bxi->scales[kqsx / 2] >> (((2 * kqsx) << 1) & 0x04)) & 0x0F);
    const float d = halfToFloat(bxi->d);
    df[i * Stride + kqsx] = ls * d;
  }
}

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadIq1S(const char *__restrict__ x,
                                         int *__restrict__ tile, int block0,
                                         int rowBlocks, int iMax) {
  using Block = hip_kquant_iq1_s_block_t;
  int *qs = tile;
  half2 *ds = reinterpret_cast<half2 *>(qs + 2 * kTileWords);
  const int kqsx = threadIdx.x % 8;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * 4) {
    const int i = rowOf<Checked>(i0 + threadIdx.y * 4 + threadIdx.x / 8, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
    const int qsPacked = wordOf2(bxi->qs, kqsx);
    const uint8_t *q = reinterpret_cast<const uint8_t *>(&qsPacked);
    const int qh = bxi->qh[kqsx];
#pragma unroll
    for (int l = 0; l < 4; ++l) {
      const int point = kIq1SGrid.points[q[l] | (((qh >> (3 * l)) & 0x07) << 8)];
      qs[i * Stride + 8 * kqsx + (2 * l + 0)] = (point >> 0) & 0x0F0F0F0F;
      qs[i * Stride + 8 * kqsx + (2 * l + 1)] = (point >> 4) & 0x0F0F0F0F;
    }
    // The grid's values are stored plus one; the offset takes it back.
    const float d1q = halfToFloat(bxi->d) * (((qh >> 11) & 0x0E) + 1);
    const float delta = -1.0f + HIP_KQUANT_IQ1_DELTA -
                        (qh & 0x8000) * (2.0f * HIP_KQUANT_IQ1_DELTA / 0x8000);
    ds[i * Stride + kqsx] = make_half2(d1q, d1q * delta);
  }
}

/// IQ4_NL and MXFP4: 32-value blocks of 4-bit codes into a 16-entry table.
template <typename Block, int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadTable16(const char *__restrict__ x,
                                            int *__restrict__ tile, int block0,
                                            int rowBlocks, int iMax) {
  constexpr bool mxfp4 = std::is_same_v<Block, hip_kquant_mxfp4_block_t>;
  int *qs = tile;
  float *df = reinterpret_cast<float *>(qs + 2 * kTileWords);
  const int kbx = threadIdx.x / 4;
  const int kqsx = threadIdx.x % 4;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps) {
    const int i = rowOf<Checked>(i0 + threadIdx.y, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks + kbx;
    const int2 v = mxfp4 ? lookup16(wordOf1(bxi->qs, kqsx), kMxfp4Values)
                         : lookup16(wordOf2(bxi->qs, kqsx), kIq4NlValues);
    const int k0 = kbx * 8 + kqsx;
    qs[i * Stride + k0 + 0] = v.x;
    qs[i * Stride + k0 + 4] = v.y;
  }

  const int kbxd = threadIdx.x % 8;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * 4) {
    const int i = rowOf<Checked>(i0 + threadIdx.y * 4 + threadIdx.x / 8, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks + kbxd;
    if constexpr (mxfp4)
      df[i * Stride + kbxd] = e8m0ToFloat(bxi->e) * 0.5f;
    else
      df[i * Stride + kbxd] = halfToFloat(bxi->d);
  }
}

template <int I, int Warps, int Stride, bool Checked>
__device__ __forceinline__ void loadIq4Xs(const char *__restrict__ x,
                                          int *__restrict__ tile, int block0,
                                          int rowBlocks, int iMax) {
  using Block = hip_kquant_iq4_xs_block_t;
  int *qs = tile;
  float *df = reinterpret_cast<float *>(qs + 2 * kTileWords);
  const int kqsx = threadIdx.x;
#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps) {
    const int i = rowOf<Checked>(i0 + threadIdx.y, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
    const int2 v = lookup16(wordOf4(bxi->qs, kqsx), kIq4NlValues);
    const int k0 = 8 * (kqsx / 4) + kqsx % 4;
    qs[i * Stride + k0 + 0] = v.x;
    qs[i * Stride + k0 + 4] = v.y;
  }

#pragma unroll
  for (int i0 = 0; i0 < I; i0 += Warps * 4) {
    const int i = rowOf<Checked>(i0 + threadIdx.y * 4 + threadIdx.x / 8, iMax);
    const Block *bxi =
        reinterpret_cast<const Block *>(x) + block0 + i * rowBlocks;
    const float d = halfToFloat(bxi->d);
    const int ls =
        ((bxi->scales_l[(threadIdx.x % 8) / 2] >> (4 * (threadIdx.x % 2))) &
         0x0F) |
        (((bxi->scales_h >> (2 * (threadIdx.x % 8))) & 0x03) << 4);
    df[i * Stride + threadIdx.x % 8] = d * (ls - 32);
  }
}

template <int Format, int I, int Warps, bool Checked>
__device__ __forceinline__ void loadWeights(const char *__restrict__ x,
                                            int *__restrict__ tile, int block0,
                                            int rowBlocks, int iMax) {
  constexpr int S = tileStride(Format);
  if constexpr (Format == HIP_KQUANT_FORMAT_Q4_K)
    loadQ4K<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_Q5_K)
    loadQ5K<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_Q6_K)
    loadQ6K<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_Q3_K)
    loadQ3K<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_Q2_K)
    loadQ2K<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_Q8_0)
    loadQ8Zero<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_Q5_0)
    loadQ5Zero<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_Q4_0)
    loadQ4Zero<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_Q4_1)
    loadQ4One<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_Q5_1)
    loadQ5One<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_MXFP4)
    loadTable16<hip_kquant_mxfp4_block_t, I, Warps, S, Checked>(x, tile, block0,
                                                     rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_IQ4_NL)
    loadTable16<hip_kquant_iq4_nl_block_t, I, Warps, S, Checked>(x, tile, block0,
                                                      rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_IQ4_XS)
    loadIq4Xs<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_IQ2_XXS)
    loadIq2Xxs<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_IQ2_XS)
    loadIq2Xs<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_IQ2_S)
    loadIq2S<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_IQ3_XXS)
    loadIq3Xxs<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_IQ3_S)
    loadIq3S<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else if constexpr (Format == HIP_KQUANT_FORMAT_IQ1_S)
    loadIq1S<I, Warps, S, Checked>(x, tile, block0, rowBlocks, iMax);
  else
    static_assert(Format < 0, "no MMQ tile load for this format");
}

// Tile products (mmq-vec-dot.cuh): adds the product of each wave's 16
// weight rows with the J activation rows over one half step (128 values from
// word `k00`) to `sum`, element l of the 16-column block j0 / 16 at
// sum[(j0 / 16) * 8 + l].

enum class Scales {
  Per32,        // one float per 32 values (D4 activations)
  Per32Ds4,     // one float per 32 values against DS4 activations' scales
  Per32WithMin, // a half2 scale and minimum per 32 values (DS4 activations)
  Per16,        // one float per 16 values
  Per16WithMin, // a half2 scale and minimum per 16 values (D4 activations)
  Q6K,          // a float per row and an 8-bit scale per 16 values
};

__host__ __device__ constexpr Scales scalesOf(int format) {
  if (format == HIP_KQUANT_FORMAT_Q4_0)
    return Scales::Per32Ds4;
  if (readsSums(format))
    return Scales::Per32WithMin;
  switch (format) {
  case HIP_KQUANT_FORMAT_Q2_K:
    return Scales::Per16WithMin;
  case HIP_KQUANT_FORMAT_Q3_K:
  case HIP_KQUANT_FORMAT_IQ2_XS:
  case HIP_KQUANT_FORMAT_IQ2_S:
    return Scales::Per16;
  case HIP_KQUANT_FORMAT_Q6_K:
    return Scales::Q6K;
  default:
    return Scales::Per32;
  }
}

template <int Format, int J>
__device__ __forceinline__ void
multiplyTiles(const int *__restrict__ x, const int *__restrict__ y,
              const __half *__restrict__ ySums, float *__restrict__ sum,
              int k00) {
  constexpr int S = tileStride(Format);
  constexpr Scales scales = scalesOf(Format);
  // 32 values (two WMMAs) per product, or 16 where scales change every 16.
  constexpr int words = scales == Scales::Per16 ||
                                scales == Scales::Per16WithMin ||
                                scales == Scales::Q6K
                            ? 4
                            : 8;

  const int *xQs = x;
  const float *xDf = reinterpret_cast<const float *>(xQs) + 2 * kTileWords;
  const half2 *xDm = reinterpret_cast<const half2 *>(xQs) + 2 * kTileWords;
  const int *xSc = reinterpret_cast<const int *>(xDf) + 1;
  const int *yQs = y + 4;
  const float *yDf = reinterpret_cast<const float *>(y);
  const half2 *yDm = reinterpret_cast<const half2 *>(y);

  const int i0 = threadIdx.y * kRowsPerWave;

  const auto step = [&](int k01) {
    const int k0 = k00 + k01;

    Operand<words> a;
    loadOperand(a, xQs + i0 * S + k0, S);

#pragma unroll
    for (int j0 = 0; j0 < J; j0 += 16) {
      Operand<words> b;
      loadOperand(b, yQs + j0 * kActivationRowWords + k01,
                  kActivationRowWords);
      const int j = j0 + Result::column();

      Result c;
      multiply(c, a, b);

      if constexpr (scales == Scales::Per16WithMin) {
        // The minimum multiplies the activations' own (scaled) sum over the
        // 16 values.
        const float dB = yDf[j * kActivationRowWords + k01 / 8];
        const float sB = __half2float(ySums[j * (kTileWords / 4) + k01 / 4]);
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int i = i0 + Result::row(l);
          const float2 dmA = __half22float2(xDm[i * S + k0 / 4]);
          sum[(j0 / 16) * 8 + l] += c.x[l] * dmA.x * dB;
          sum[(j0 / 16) * 8 + l] -= dmA.y * sB;
        }
      } else if constexpr (scales == Scales::Per32WithMin) {
        const float2 dsB = __half22float2(yDm[j * kActivationRowWords + k01 / 8]);
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int i = i0 + Result::row(l);
          const float2 dmA = __half22float2(xDm[i * S + k0 / 8]);
          sum[(j0 / 16) * 8 + l] += dmA.x * dsB.x * c.x[l];
          sum[(j0 / 16) * 8 + l] += dmA.y * dsB.y;
        }
      } else {
        float dB;
        if constexpr (scales == Scales::Per32Ds4)
          dB = __low2float(yDm[j * kActivationRowWords + k01 / 8]);
        else
          dB = yDf[j * kActivationRowWords + k01 / 8];
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int i = i0 + Result::row(l);
          if constexpr (scales == Scales::Per32 || scales == Scales::Per32Ds4) {
            const float dA = xDf[i * S + k0 / 8];
            sum[(j0 / 16) * 8 + l] += c.x[l] * dA * dB;
          } else if constexpr (scales == Scales::Per16) {
            sum[(j0 / 16) * 8 + l] += c.x[l] * xDf[i * S + k0 / 4] * dB;
          } else {
            const int8_t *sc =
                reinterpret_cast<const int8_t *>(xSc + i * S + k00 / 16);
            sum[(j0 / 16) * 8 + l] += c.x[l] * sc[k01 / 4] * xDf[i * S] * dB;
          }
        }
      }
    }
  };
  // Unrolled whole, as the compiler unrolls them, the narrowest tiles of the
  // formats with a float scale per 16 or 32 values keep every step's operands
  // live at once and use every register or spill: two steps at a time there.
  if constexpr (J <= 32 && (scales == Scales::Per32 ||
                            scales == Scales::Per32Ds4 ||
                            scales == Scales::Per16)) {
#pragma unroll 2
    for (int k01 = 0; k01 < kTileWords; k01 += words)
      step(k01);
  } else {
    for (int k01 = 0; k01 < kTileWords; k01 += words)
      step(k01);
  }
}

/// A routed product's (expert, column tile) pairs in expert order, as
/// llama.cpp's mm_ids_helper lists them (tile_spec): entry i the i-th pair,
/// expert << 16 | tile, where expert e has
/// ceil((expertBounds[e + 1] - expertBounds[e]) / J) tiles; -1 past the last
/// of the `entries` (the grid's column tiles). One block.
constexpr int kTileTableThreads = 1024;
// (A template: the header's translation units each instantiate it.)
template <int = 0>
__global__ void __launch_bounds__(kTileTableThreads)
    moeTileTableKernel(const int32_t *__restrict__ expertBounds, int experts,
                       int J, int32_t *__restrict__ table, int entries) {
  __shared__ int offsets[kTileTableThreads];
  __shared__ int carry;
  if (threadIdx.x == 0)
    carry = 0;
  __syncthreads();
  for (int base = 0; base < experts; base += kTileTableThreads) {
    const int e = base + threadIdx.x;
    const int tiles =
        e < experts ? (expertBounds[e + 1] - expertBounds[e] + J - 1) / J : 0;
    offsets[threadIdx.x] = tiles;
    __syncthreads();
    // Inclusive sum over the block (Hillis-Steele).
    for (int offset = 1; offset < kTileTableThreads; offset <<= 1) {
      const int value =
          threadIdx.x >= offset ? offsets[threadIdx.x - offset] : 0;
      __syncthreads();
      offsets[threadIdx.x] += value;
      __syncthreads();
    }
    const int first = carry + offsets[threadIdx.x] - tiles;
    for (int t = 0; t < tiles && first + t < entries; ++t)
      table[first + t] = (e << 16) | t;
    __syncthreads();
    if (threadIdx.x == kTileTableThreads - 1)
      carry += offsets[threadIdx.x];
    __syncthreads();
  }
  for (int i = carry + threadIdx.x; i < entries; i += kTileTableThreads)
    table[i] = -1;
}

/// The weight tile multiplied by J activation rows (blockIdx.x's I weight
/// rows, blockIdx.y's activation rows, blockIdx.z's sample). Activations are
/// `[sample][K / 128][column]` MMQ blocks. A routed product (`idsDst`) has
/// its columns sorted by expert, expert e's [expertBounds[e],
/// expertBounds[e + 1]); blockIdx.y is the blockIdx.y-th of its (expert,
/// column tile) pairs (tileTable, moeTileTableKernel's), and column c goes to
/// output row
/// idsDst[c].
template <int Format, int J, bool Checked>
__global__ void __launch_bounds__(tileThreads(Format, J), 2)
    mmqKernel(const char *__restrict__ x, const int *__restrict__ y,
              const int32_t *__restrict__ idsDst,
              const int32_t *__restrict__ expertBounds,
              const int32_t *__restrict__ tileTable,
              float *__restrict__ dst, const int rows, const int outputColumns,
              const int rowBlocks, const int columns, const int outputStride,
              const int stepBlocks, const int channels,
              const int weightChannelStride, const int activationSampleStride,
              const int outputSampleStride) {
#if defined(HIP_KQUANT_MMQ_DEVICE)
  constexpr int threads = tileThreads(Format, J);
  constexpr int warps = threads / kWarpSize;
  constexpr int I = tileRows(Format, J);
  constexpr int qk = blockValues(Format);
  static_assert(threads != 0 && I == warps * kRowsPerWave);
  const int thread = threadIdx.y * kWarpSize + threadIdx.x;

  // The tile's output row ids, its activation rows and its weight rows. The
  // operands are read 16 bytes at a time: the dynamic buffer must not follow
  // the static routedTile at a mere 4-byte boundary.
  extern __shared__ __align__(16) int shared[];
  int *ids = shared;
  int *tileY = shared + J;
  int *tileX = tileY + padTo(J * kActivationRowWords, threads);
  __half *ySums = reinterpret_cast<__half *>(tileX + I * tileStride(Format));

  __shared__ int routedTile[2];
  if (thread < J)
    ids[thread] = thread;
  if (idsDst && thread == 0) {
    const int32_t pair = tileTable[blockIdx.y];
    routedTile[0] = pair < 0 ? -1 : pair >> 16;
    routedTile[1] = pair & 0xffff;
  }
  __syncthreads();
  if (idsDst && routedTile[0] < 0)
    return;

  const int sample = idsDst ? 0 : blockIdx.z;
  const int channel = idsDst ? routedTile[0] : 0;
  const int jt = idsDst ? routedTile[1] : blockIdx.y;
  const int it = blockIdx.x;

  int colLow = 0;
  int colDiff = outputColumns;
  int offsetY = sample * activationSampleStride;
  int offsetDst = sample * outputSampleStride + jt * J * outputStride;
  if (idsDst) {
    colLow = expertBounds[channel + 0];
    colDiff = expertBounds[channel + 1] - colLow;
    offsetY = 0;
    offsetDst = 0;
    if (thread < J)
      ids[thread] = idsDst[colLow + jt * J + thread];
    __syncthreads();
  }
  offsetY += (colLow + jt * J) * (sizeof(ActivationBlock) / sizeof(int));
  offsetDst += it * I;
  const int lastColumn = colDiff - jt * J - 1;
  // The last weight row of the tile: rows past the matrix's are not written.
  const int iMax = min(I, rows - it * I) - 1;
  const int offsetX = channel * weightChannelStride + it * I * rowBlocks;

  const int *yTile = y + offsetY;
  constexpr int blocksPerStep = kReductionStep / qk;
  constexpr int activationWords = sizeof(ActivationBlock) / sizeof(int);
  float sum[J * I / threads] = {0.0f};

  // A 32-value format's rows may end in part of a step (stepBlocks, at
  // least one step): the last step is loaded shifted back to end with the
  // rows, its activations packed shifted alike with the values the earlier
  // steps hold zero (packMmqQ8_1Kernel). Ending in a half or less, it skips
  // its first half, which the packing leaves out.
  constexpr int halfStepBlocks = blocksPerStep / 2;
  const int partBlocks = stepBlocks % blocksPerStep;
  const int steps = (stepBlocks + blocksPerStep - 1) / blocksPerStep;
  for (int step = 0; step < steps; ++step) {
    const bool shifted = partBlocks != 0 && step == steps - 1;
    const bool halfOnly = shifted && partBlocks <= halfStepBlocks;
    const int kb0 = shifted ? stepBlocks - blocksPerStep : step * blocksPerStep;
    // The step's first packed half.
    const int half0 = 2 * step - (halfOnly ? 1 : 0);
    loadWeights<Format, I, warps, Checked>(x, tileX, offsetX + kb0, rowBlocks,
                                           iMax);
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      if (halfOnly && half == 0)
        continue;
      const int *by0 = yTile + columns * (half0 + half) * activationWords;
#pragma unroll
      for (int l0 = 0; l0 < J * kActivationRowWords; l0 += threads)
        tileY[l0 + thread] = by0[l0 + thread];
      __syncthreads();
      if constexpr (activationSums(Format, J) != 0) {
        // Each sum: 16 values of one row times their 32 values' scale.
        for (int p = thread; p < activationSums(Format, J); p += threads) {
          const int j = p / (kTileWords / 4);
          const int g = p % (kTileWords / 4);
          const int *q = tileY + j * kActivationRowWords + 4 + g * 4;
          int total = 0;
#pragma unroll
          for (int w = 0; w < 4; ++w)
            total = __builtin_amdgcn_sudot4(true, q[w], true, 0x01010101, total,
                                            false);
          ySums[p] =
              __float2half(total * reinterpret_cast<const float *>(
                                       tileY)[j * kActivationRowWords + g / 2]);
        }
        __syncthreads();
      }
      multiplyTiles<Format, J>(tileX, tileY, ySums, sum, half * kTileWords);
      __syncthreads();
    }
  }

  // Each wave writes its 16 rows of the J columns.
  float *out = dst + offsetDst;
  const int i0 = threadIdx.y * kRowsPerWave;
#pragma unroll
  for (int j0 = 0; j0 < J; j0 += 16) {
#pragma unroll
    for (int l = 0; l < 8; ++l) {
      const int j = j0 + Result::column();
      if (j > lastColumn)
        continue;
      const int i = i0 + Result::row(l);
      if (Checked && i > iMax)
        continue;
      out[ids[j] * outputStride + i] = sum[(j0 / 16) * 8 + l];
    }
  }
#endif
}

} // namespace kquant_mmq

#endif // HIP_KQUANT_MMQ_DEVICE_H
