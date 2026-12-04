/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The layouts and decode formulas follow ggml-common.h and ggml-quants.c in
// llama.cpp at commit 1623d8ce47bc0bee9757068780c23ca7abd45160, and the
// sixteen-level table lookup is get_int_from_table_16 of
// ggml/src/ggml-cuda/vecdotq.cuh at the same commit. llama.cpp is Copyright
// (c) 2023-2026 The ggml authors and is distributed under the MIT License; see
// lib/Runtime/Kernels/licenses/llama.cpp/LICENSE.

//===- kquant_group_view.h - packed weight groups as Q8_1 reads them -----===//
//
// Every packed weight format but Q4_K, Q5_K and Q6_K (whose products have
// kernels of their own) reaches the Q8_1 products through one decoder: a
// 32-value group of a block, unpacked into eight words of four signed bytes,
// an integer scale per 16-value half, a float factor and, for formats with a
// minimum, a float offset per half against the activation's sum. The group
// is worth
//
//   factor * (scale[0] * <words 0-3, a> + scale[1] * <words 4-7, a>)
//     + offset[0] * sum(a 0-15) + offset[1] * sum(a 16-31)
//
// times the activation's scale, where `a` are the activation's quants. A
// group is unpacked once however many activation rows read it.
//
// Each translation unit that includes this gets its own copy of the tables
// in constant memory.
//
//===----------------------------------------------------------------------===//

#ifndef HIP_KQUANT_GROUP_VIEW_H
#define HIP_KQUANT_GROUP_VIEW_H

#include "hip/kquant_abi.h"
#include "hip/kquant_iquant_grids.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

namespace kquant_view {

using Q8ZeroBlock = hip_kquant_q8_0_block_t;
using Q4ZeroBlock = hip_kquant_q4_0_block_t;
using Q4OneBlock = hip_kquant_q4_1_block_t;
using Q5ZeroBlock = hip_kquant_q5_0_block_t;
using Q5OneBlock = hip_kquant_q5_1_block_t;
using Iq4NlBlock = hip_kquant_iq4_nl_block_t;
using Mxfp4Block = hip_kquant_mxfp4_block_t;
using Q2KBlock = hip_kquant_q2_k_block_t;
using Q3KBlock = hip_kquant_q3_k_block_t;
using Iq4XsBlock = hip_kquant_iq4_xs_block_t;
using Iq2XxsBlock = hip_kquant_iq2_xxs_block_t;
using Iq2XsBlock = hip_kquant_iq2_xs_block_t;
using Iq2SBlock = hip_kquant_iq2_s_block_t;
using Iq3XxsBlock = hip_kquant_iq3_xxs_block_t;
using Iq3SBlock = hip_kquant_iq3_s_block_t;
using Iq1SBlock = hip_kquant_iq1_s_block_t;
using Iq1MBlock = hip_kquant_iq1_m_block_t;

static __constant__ int8_t kIq4NlValues[16] = {HIP_KQUANT_IQ4_NL_VALUES};
// An MXFP4 code as GGML decodes it: twice its E2M1 value.
static __constant__ int8_t kMxfp4Values[16] = {0, 1,  2,  3,  4,  6,  8,  12,
                                        0, -1, -2, -3, -4, -6, -8, -12};
static __constant__ uint64_t kIq2XxsGrid[256] = {HIP_KQUANT_IQ2_XXS_GRID};
static __constant__ uint64_t kIq2XsGrid[512] = {HIP_KQUANT_IQ2_XS_GRID};
static __constant__ uint64_t kIq2SGrid[1024] = {HIP_KQUANT_IQ2_S_GRID};
static __constant__ uint32_t kIq3XxsGrid[256] = {HIP_KQUANT_IQ3_XXS_GRID};
static __constant__ uint32_t kIq3SGrid[512] = {HIP_KQUANT_IQ3_S_GRID};
static __constant__ uint64_t kIq1SGrid[2048] = {HIP_KQUANT_IQ1_S_GRID};

struct GroupView {
  int words[8];
  int scale[2];
  float factor;
  float offset[2];
  bool hasOffset;
};

__device__ __forceinline__ float halfToFloat(uint16_t bits) {
  __half_raw raw;
  raw.x = bits;
  return __half2float(__half(raw));
}

__device__ __forceinline__ uint32_t loadWord(const void *address) {
  uint32_t value;
  __builtin_memcpy(&value, address, sizeof(value));
  return value;
}

__device__ __forceinline__ int signedDot4(int lhs, int rhs, int accumulator) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__GFX11__) || defined(__GFX12__))
  return __builtin_amdgcn_sudot4(true, lhs, true, rhs, accumulator, false);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
  return __builtin_amdgcn_sdot4(lhs, rhs, accumulator, false);
#else
  for (int i = 0; i < 4; ++i)
    accumulator += static_cast<int8_t>(lhs >> (8 * i)) *
                   static_cast<int8_t>(rhs >> (8 * i));
  return accumulator;
#endif
}

/// Words 0-3 of a 32-value block whose sixteen bytes hold values 0-15 in
/// their low nibbles and 16-31 in their high ones, then words 4-7: the four
/// four-bit codes of word `word`, one per byte.
__device__ __forceinline__ uint32_t nibbleCodes(const uint8_t *packed,
                                                int word) {
  const uint32_t bytes = loadWord(packed + 4 * (word % 4));
  return word < 4 ? bytes & 0x0f0f0f0fU : (bytes >> 4) & 0x0f0f0f0fU;
}

/// Four four-bit codes, one per byte, looked up in a sixteen-entry table of
/// signed bytes: two byte permutations over each half of the table, and a
/// third choosing between them by each code's top bit.
__device__ __forceinline__ int lookUp16(uint32_t codes, const int8_t *table) {
  uint32_t values[4];
  __builtin_memcpy(values, table, sizeof(values));
  const uint32_t low =
      __builtin_amdgcn_perm(values[1], values[0], codes & 0x07070707U);
  const uint32_t high =
      __builtin_amdgcn_perm(values[3], values[2], codes & 0x07070707U);
  const uint32_t select = 0x03020100U | ((codes & 0x08080808U) >> 1);
  return static_cast<int>(__builtin_amdgcn_perm(high, low, select));
}

/// The eight sign bits a seven-bit index stands for: the index and its
/// parity as the eighth, GGML's `ksigns_iq2xs`.
__device__ __forceinline__ uint32_t signsOf(uint32_t index) {
  return index | ((__popc(index) & 1U) << 7);
}

/// Four grid magnitudes as signed bytes, each negated where its bit in
/// `signs` is set. Every lattice grid's magnitudes are between 1 and 127, so a
/// byte is negated as its complement plus one without carrying into the next:
/// the four bits are spread to a byte mask and applied to all four at once.
__device__ __forceinline__ int applySigns(uint32_t magnitudes,
                                          uint32_t signs) {
  const uint32_t spread = ((signs & 0x0fU) * 0x00204081U) & 0x01010101U;
  const uint32_t mask = spread * 0xffU;
  return static_cast<int>((magnitudes ^ mask) + spread);
}

/// Eight ternary IQ1 values with their offset folded in: eight times the
/// grid value, plus or minus one, so the offset of one eighth stays integer.
/// A grid byte is -1, 0 or 1, so eight times it is -8, 0 or 8 and adding
/// plus or minus one gives -9 to 9: no byte carries into the next.
__device__ __forceinline__ void iq1Words(uint64_t grid, bool negativeOffset,
                                         int &low, int &high) {
  const uint32_t one = negativeOffset ? 0xffffffffU : 0x01010101U;
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const uint32_t values = static_cast<uint32_t>(grid >> (32 * half));
    const uint32_t eight = (values << 3) & 0xf8f8f8f8U;
    uint32_t result = 0;
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
      const int byte = static_cast<int8_t>(eight >> (8 * lane)) +
                       static_cast<int8_t>(one >> (8 * lane));
      result |= (static_cast<uint32_t>(byte) & 0xffU) << (8 * lane);
    }
    (half == 0 ? low : high) = static_cast<int>(result);
  }
}

/// A view with one scale for both halves and no offset.
__device__ __forceinline__ void setPlainScale(GroupView &view, int scale,
                                              float factor) {
  view.scale[0] = view.scale[1] = scale;
  view.factor = factor;
  view.hasOffset = false;
}

// Half the power of two an E8M0 exponent encodes, as GGML reads an MXFP4
// exponent; the two smallest exponents decode to subnormals.
__device__ __forceinline__ float e8m0Half(uint8_t exponent) {
  const uint32_t bits = exponent < 2
                            ? 0x00200000U << exponent
                            : static_cast<uint32_t>(exponent - 1) << 23;
  return __uint_as_float(bits);
}

//===----------------------------------------------------------------------===//
// The 32-value formats: the group is the block.
//===----------------------------------------------------------------------===//

__device__ __forceinline__ void unpackGroup(const Q8ZeroBlock &weight, int,
                                            GroupView &view) {
#pragma unroll
  for (int word = 0; word < 8; ++word)
    view.words[word] = static_cast<int>(loadWord(weight.qs + 4 * word));
  setPlainScale(view, 1, halfToFloat(weight.d));
}

/// Q4_0: four-bit quants less eight. Each byte is 0 to 15, so adding 0x78
/// cannot carry, and flipping the top bit then leaves the byte less eight.
__device__ __forceinline__ void unpackGroup(const Q4ZeroBlock &weight, int,
                                            GroupView &view) {
#pragma unroll
  for (int word = 0; word < 8; ++word)
    view.words[word] = static_cast<int>(
        (nibbleCodes(weight.qs, word) + 0x78787878U) ^ 0x80808080U);
  setPlainScale(view, 1, halfToFloat(weight.d));
}

/// Q4_1: four-bit quants plus the minimum.
__device__ __forceinline__ void unpackGroup(const Q4OneBlock &weight, int,
                                            GroupView &view) {
#pragma unroll
  for (int word = 0; word < 8; ++word)
    view.words[word] = static_cast<int>(nibbleCodes(weight.qs, word));
  setPlainScale(view, 1, halfToFloat(weight.d));
  view.offset[0] = view.offset[1] = halfToFloat(weight.m);
  view.hasOffset = true;
}

/// The fifth bits of values 4 word to 4 word + 3, from `qh`'s bit per value,
/// as 0x10 in their bytes.
__device__ __forceinline__ uint32_t fifthBits(uint32_t highBits, int word) {
  return ((((highBits >> (4 * word)) & 0x0fU) * 0x00204081U) & 0x01010101U)
         << 4;
}

/// Q5_0: five-bit quants less sixteen. Each byte is 0 to 31, so adding 0x70
/// cannot carry, and flipping the top bit then leaves the byte less sixteen.
__device__ __forceinline__ void unpackGroup(const Q5ZeroBlock &weight, int,
                                            GroupView &view) {
  const uint32_t highBits = loadWord(weight.qh);
#pragma unroll
  for (int word = 0; word < 8; ++word)
    view.words[word] = static_cast<int>(
        ((nibbleCodes(weight.qs, word) | fifthBits(highBits, word)) +
         0x70707070U) ^
        0x80808080U);
  setPlainScale(view, 1, halfToFloat(weight.d));
}

/// Q5_1: five-bit quants plus the minimum.
__device__ __forceinline__ void unpackGroup(const Q5OneBlock &weight, int,
                                            GroupView &view) {
  const uint32_t highBits = loadWord(weight.qh);
#pragma unroll
  for (int word = 0; word < 8; ++word)
    view.words[word] = static_cast<int>(nibbleCodes(weight.qs, word) |
                                        fifthBits(highBits, word));
  setPlainScale(view, 1, halfToFloat(weight.d));
  view.offset[0] = view.offset[1] = halfToFloat(weight.m);
  view.hasOffset = true;
}

__device__ __forceinline__ void unpackGroup(const Iq4NlBlock &weight, int,
                                            GroupView &view) {
#pragma unroll
  for (int word = 0; word < 8; ++word)
    view.words[word] = lookUp16(nibbleCodes(weight.qs, word), kIq4NlValues);
  setPlainScale(view, 1, halfToFloat(weight.d));
}

/// MXFP4: the codes' levels, and half the block's power of two.
__device__ __forceinline__ void unpackGroup(const Mxfp4Block &weight, int,
                                            GroupView &view) {
#pragma unroll
  for (int word = 0; word < 8; ++word)
    view.words[word] = lookUp16(nibbleCodes(weight.qs, word), kMxfp4Values);
  setPlainScale(view, 1, e8m0Half(weight.e));
}

//===----------------------------------------------------------------------===//
// The 256-value formats: group `group` is values 32 group to 32 group + 31.
//===----------------------------------------------------------------------===//

/// Q2_K: two-bit quants with a four-bit scale and minimum per 16 values.
__device__ __forceinline__ void unpackGroup(const Q2KBlock &weight, int group,
                                            GroupView &view) {
  const int shift = 2 * (group % 4);
  const uint8_t *quants = weight.qs + (group / 4) * 32;
#pragma unroll
  for (int word = 0; word < 8; ++word)
    view.words[word] =
        static_cast<int>((loadWord(quants + 4 * word) >> shift) & 0x03030303U);
  const uint8_t low = weight.scales[2 * group];
  const uint8_t high = weight.scales[2 * group + 1];
  view.scale[0] = low & 0x0f;
  view.scale[1] = high & 0x0f;
  view.factor = halfToFloat(weight.d);
  const float minimum = halfToFloat(weight.dmin);
  view.offset[0] = -minimum * static_cast<float>(low >> 4);
  view.offset[1] = -minimum * static_cast<float>(high >> 4);
  view.hasOffset = true;
}

/// Q3_K's six-bit scale of 16-value sub-block `subBlock`, less 32: four low
/// bits from the first eight bytes, two high bits from the last four.
__device__ __forceinline__ int q3kScale(const uint8_t *packed, int subBlock) {
  const int quarter = subBlock / 4;
  const int lane = subBlock % 4;
  const uint8_t lowByte = packed[(quarter & 1) * 4 + lane];
  const int low = quarter < 2 ? lowByte & 0x0f : lowByte >> 4;
  const int high = (packed[8 + lane] >> (2 * quarter)) & 0x03;
  return (low | (high << 4)) - 32;
}

/// Q3_K: two low bits and a high bit per value, less four where the high bit
/// is clear.
__device__ __forceinline__ void unpackGroup(const Q3KBlock &weight, int group,
                                            GroupView &view) {
  const int half = group / 4;
  const int shift = group % 4;
#pragma unroll
  for (int word = 0; word < 8; ++word) {
    const uint32_t low =
        (loadWord(weight.qs + half * 32 + 4 * word) >> (2 * shift)) &
        0x03030303U;
    const uint32_t high =
        ((loadWord(weight.hmask + 4 * word) >> (4 * half + shift)) &
         0x01010101U)
        << 2;
    // Less four for each byte without borrowing across them: a value below
    // four keeps its low two bits with every higher bit set.
    const uint32_t value = low | high;
    view.words[word] = static_cast<int>(
        (value & 0x03030303U) | ((~value & 0x04040404U) * 0x3fU));
  }
  view.scale[0] = q3kScale(weight.scales, 2 * group);
  view.scale[1] = q3kScale(weight.scales, 2 * group + 1);
  view.factor = halfToFloat(weight.d);
  view.hasOffset = false;
}

/// IQ4_XS: IQ4_NL's levels with a six-bit scale per group, less 32.
__device__ __forceinline__ void unpackGroup(const Iq4XsBlock &weight,
                                            int group, GroupView &view) {
  const uint8_t *codes = weight.qs + 16 * group;
#pragma unroll
  for (int word = 0; word < 8; ++word)
    view.words[word] = lookUp16(nibbleCodes(codes, word), kIq4NlValues);
  const int low = (weight.scales_l[group / 2] >> (4 * (group % 2))) & 0x0f;
  const int high = (weight.scales_h >> (2 * group)) & 0x03;
  setPlainScale(view, (low | (high << 4)) - 32, halfToFloat(weight.d));
}

/// IQ2_XXS: four points of eight from a 256-point grid, seven-bit sign
/// indices, and one scale weighing the 32 values as (2s + 1) / 8.
__device__ __forceinline__ void unpackGroup(const Iq2XxsBlock &weight,
                                            int group, GroupView &view) {
  const uint32_t indices =
      weight.qs[4 * group] | static_cast<uint32_t>(weight.qs[4 * group + 1])
                                 << 16;
  const uint32_t signsAndScale =
      weight.qs[4 * group + 2] | static_cast<uint32_t>(weight.qs[4 * group + 3])
                                     << 16;
#pragma unroll
  for (int point = 0; point < 4; ++point) {
    const uint64_t grid = kIq2XxsGrid[(indices >> (8 * point)) & 0xffU];
    const uint32_t signs = signsOf((signsAndScale >> (7 * point)) & 127U);
    view.words[2 * point] = applySigns(static_cast<uint32_t>(grid), signs);
    view.words[2 * point + 1] =
        applySigns(static_cast<uint32_t>(grid >> 32), signs >> 4);
  }
  setPlainScale(view, static_cast<int>(2 * (signsAndScale >> 28) + 1),
                halfToFloat(weight.d) * 0.125f);
}

/// IQ2_XS: four points of eight from a 512-point grid, each a sixteen-bit word
/// with a seven-bit sign index, and a scale per 16-value half.
__device__ __forceinline__ void unpackGroup(const Iq2XsBlock &weight,
                                            int group, GroupView &view) {
#pragma unroll
  for (int point = 0; point < 4; ++point) {
    const uint32_t packed = weight.qs[4 * group + point];
    const uint64_t grid = kIq2XsGrid[packed & 511U];
    const uint32_t signs = signsOf(packed >> 9);
    view.words[2 * point] = applySigns(static_cast<uint32_t>(grid), signs);
    view.words[2 * point + 1] =
        applySigns(static_cast<uint32_t>(grid >> 32), signs >> 4);
  }
  const int scales = weight.scales[group];
  view.scale[0] = 2 * (scales & 0x0f) + 1;
  view.scale[1] = 2 * (scales >> 4) + 1;
  view.factor = halfToFloat(weight.d) * 0.125f;
  view.hasOffset = false;
}

/// IQ2_S: four points of eight from a 1024-point grid with their sign bits
/// stored outright, and a scale per 16-value half.
__device__ __forceinline__ void unpackGroup(const Iq2SBlock &weight, int group,
                                            GroupView &view) {
  const uint8_t *signs =
      weight.qs + HIP_KQUANT_BLOCK_ELEMENTS / 8 + 4 * group;
  const int high = weight.qh[group];
#pragma unroll
  for (int point = 0; point < 4; ++point) {
    const uint64_t grid = kIq2SGrid[weight.qs[4 * group + point] |
                                    ((high << (8 - 2 * point)) & 0x300)];
    view.words[2 * point] =
        applySigns(static_cast<uint32_t>(grid), signs[point]);
    view.words[2 * point + 1] =
        applySigns(static_cast<uint32_t>(grid >> 32),
                   static_cast<uint32_t>(signs[point]) >> 4);
  }
  const int scales = weight.scales[group];
  view.scale[0] = 2 * (scales & 0x0f) + 1;
  view.scale[1] = 2 * (scales >> 4) + 1;
  view.factor = halfToFloat(weight.d) * 0.125f;
  view.hasOffset = false;
}

/// IQ3_XXS: eight points of four from a 256-point grid, and a word holding
/// four seven-bit sign indices and a scale weighing the 32 values as
/// (2s + 1) / 4.
__device__ __forceinline__ void unpackGroup(const Iq3XxsBlock &weight,
                                            int group, GroupView &view) {
  const uint8_t *points = weight.qs + 8 * group;
  const uint32_t signsAndScale =
      loadWord(weight.qs + HIP_KQUANT_BLOCK_ELEMENTS / 4 + 4 * group);
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    const uint32_t signs = signsOf((signsAndScale >> (7 * pair)) & 127U);
    view.words[2 * pair] = applySigns(kIq3XxsGrid[points[2 * pair]], signs);
    view.words[2 * pair + 1] =
        applySigns(kIq3XxsGrid[points[2 * pair + 1]], signs >> 4);
  }
  setPlainScale(view, static_cast<int>(2 * (signsAndScale >> 28) + 1),
                halfToFloat(weight.d) * 0.25f);
}

/// IQ3_S: eight points of four from a 512-point grid, eight sign bits per
/// eight values, and a scale weighing the 32 values as 2s + 1.
__device__ __forceinline__ void unpackGroup(const Iq3SBlock &weight, int group,
                                            GroupView &view) {
  const uint8_t *points = weight.qs + 8 * group;
  const int high = weight.qh[group];
#pragma unroll
  for (int pair = 0; pair < 4; ++pair) {
    const uint32_t signs = weight.signs[4 * group + pair];
    view.words[2 * pair] = applySigns(
        kIq3SGrid[points[2 * pair] | ((high << (8 - 2 * pair)) & 256)], signs);
    view.words[2 * pair + 1] = applySigns(
        kIq3SGrid[points[2 * pair + 1] | ((high << (7 - 2 * pair)) & 256)],
        signs >> 4);
  }
  setPlainScale(view,
                1 + 2 * ((weight.scales[group / 2] >> (4 * (group % 2))) & 0x0f),
                halfToFloat(weight.d));
}

/// IQ1_S: four points of eight ternary values, a shared offset of an eighth
/// whose sign the group chooses, and a scale of 2s + 1.
__device__ __forceinline__ void unpackGroup(const Iq1SBlock &weight, int group,
                                            GroupView &view) {
  const uint32_t high = weight.qh[group];
  const bool negative = (high & 0x8000U) != 0;
#pragma unroll
  for (int point = 0; point < 4; ++point) {
    const uint64_t grid = kIq1SGrid[weight.qs[4 * group + point] |
                                    (((high >> (3 * point)) & 7) << 8)];
    iq1Words(grid, negative, view.words[2 * point], view.words[2 * point + 1]);
  }
  setPlainScale(view, static_cast<int>(2 * ((high >> 12) & 7) + 1),
                halfToFloat(weight.d) * 0.125f);
}

/// IQ1_M: as IQ1_S, with the offset's sign per eight values and a scale per
/// sixteen. The binary16 block scale is spread over the top nibbles of the
/// four scale words.
__device__ __forceinline__ void unpackGroup(const Iq1MBlock &weight, int group,
                                            GroupView &view) {
  uint16_t scales[4];
  __builtin_memcpy(scales, weight.scales, sizeof(scales));
  const uint16_t blockScale = (scales[0] >> 12) | ((scales[1] >> 8) & 0x00f0) |
                              ((scales[2] >> 4) & 0x0f00) |
                              (scales[3] & 0xf000);
#pragma unroll
  for (int point = 0; point < 4; ++point) {
    const uint8_t high = weight.qh[2 * group + point / 2];
    const int index = weight.qs[4 * group + point] |
                      ((point % 2 == 0 ? high << 8 : high << 4) & 0x700);
    const bool negative = (high & (point % 2 == 0 ? 0x08 : 0x80)) != 0;
    iq1Words(kIq1SGrid[index], negative, view.words[2 * point],
             view.words[2 * point + 1]);
  }
#pragma unroll
  for (int half = 0; half < 2; ++half)
    view.scale[half] =
        2 * ((scales[group / 2] >> (6 * (group % 2) + 3 * half)) & 0x7) + 1;
  view.factor = halfToFloat(blockScale) * 0.125f;
  view.hasOffset = false;
}

//===----------------------------------------------------------------------===//
// Products against Q8_1 activations.
//===----------------------------------------------------------------------===//

/// Whether the format reaches the products through a group view.
template <typename Block, typename = void>
inline constexpr bool kHasGroupView = false;
template <typename Block>
inline constexpr bool kHasGroupView<
    Block, std::void_t<decltype(unpackGroup(std::declval<const Block &>(), 0,
                                            std::declval<GroupView &>()))>> =
    true;

/// A block type's format identifier and values per block (HIP_KQUANT_FORMATS).
template <typename Block> struct BlockTraits;
#define HIP_KQUANT_BLOCK_TRAITS(NAME, name, id, blockValues, bytes, alignment) \
  template <> struct BlockTraits<hip_kquant_##name##_block_t> {                \
    static constexpr int format = id;                                          \
    static constexpr int values = blockValues;                                 \
  };
HIP_KQUANT_FORMATS(HIP_KQUANT_BLOCK_TRAITS)
#undef HIP_KQUANT_BLOCK_TRAITS

/// One group's view against one row of Q8_1 activation words.
__device__ __forceinline__ float dotView(const GroupView &view,
                                         const int *activationWords,
                                         float activationScale) {
  int dots[2] = {0, 0};
#pragma unroll
  for (int word = 0; word < 8; ++word)
    dots[word / 4] =
        signedDot4(activationWords[word], view.words[word], dots[word / 4]);
  float result = view.factor * static_cast<float>(view.scale[0] * dots[0] +
                                                  view.scale[1] * dots[1]);
  if (view.hasOffset) {
    int sums[2] = {0, 0};
#pragma unroll
    for (int word = 0; word < 8; ++word)
      sums[word / 4] =
          signedDot4(activationWords[word], 0x01010101, sums[word / 4]);
    result += view.offset[0] * static_cast<float>(sums[0]) +
              view.offset[1] * static_cast<float>(sums[1]);
  }
  return activationScale * result;
}

} // namespace kquant_view

#endif // HIP_KQUANT_GROUP_VIEW_H
