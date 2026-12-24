/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip_token_major_gqa for a step of many query tokens (a prompt) on RDNA3's
// matrix cores (WMMA): flash attention whose score and value products are
// 16x16x16 F16 tiles accumulated in F32, computed transposed (S^T = K Q^T,
// O^T = V^T P^T) so that a lane holds one query row's scores. A block takes
// 16, 32 or 64 query rows - (token, head) pairs of one KV head's group, head
// fastest - of one sequence, 16 a wave (or a group of waves splitting a wide
// head's columns), and walks the keys a tile at a time, reading
// each tile's keys, values and mask entries a tile ahead. A tile the mask
// removes for every token of the block takes no products (a sparse
// attention's mask keeps only picked cells; a causal one, the keys up to the
// block's last token). Keys may be wider than values (latent attention, whose
// values are the keys' first columns). When the rows are too few to fill the
// device (a decode step), the keys are split over blocks, each block taking
// every keySplits-th tile, and the blocks' partial results are merged as the
// tile kernel merges its parallel blocks'.

#include "hip_arch_compat.h"
#include "token_major_gqa_tile.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <cstdint>
#include <cstring>

namespace token_major_gqa {
namespace {

#if defined(__HIP_DEVICE_COMPILE__) && HIPDNN_HAS_WMMA && !HIPDNN_WMMA_GFX12
#define HIP_TOKEN_MAJOR_GQA_WMMA 1
#endif

typedef _Float16 Half16 __attribute__((ext_vector_type(16)));
typedef float Float8 __attribute__((ext_vector_type(8)));

constexpr int kWarp = 32;
constexpr int kTileRows = 16;
// Shared rows padded by 16 bytes, so that the 16 lanes reading a fragment's
// rows find different banks.
constexpr int kPad = 8;
constexpr uint16_t kMinusInfinity = 0xFC00;

// A lane holds one query row's scores - those of the even or odd keys of each
// 16, its partner lane 16 away the others - so the softmax takes one
// cross-lane step. Each wave takes 16 query rows and up to 128 of the head's
// columns, their queries and outputs in registers (heads wider than that are
// split over waves); the queries are scaled into base 2 so that the
// exponentials are exp2.
// P^T's fragments are the scores' registers: a lane's even keys then its
// partner's odd ones, the order the value tile keeps its keys in (keySlot).

typedef uint32_t U32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t U32x8 __attribute__((ext_vector_type(8)));
constexpr float kLog2e = 1.4426950408889634f;

/// A fragment row of 16 F16 values from 16-byte aligned shared memory, read
/// as words.
__device__ __forceinline__ Half16 loadFragment(const _Float16 *p) {
  const U32x4 lo = *reinterpret_cast<const U32x4 *>(p);
  const U32x4 hi = *reinterpret_cast<const U32x4 *>(p + 8);
  return __builtin_bit_cast(
      Half16, U32x8{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w});
}

#if defined(HIP_TOKEN_MAJOR_GQA_WMMA)
/// The value of lane (lane + 16) % 32.
__device__ __forceinline__ uint32_t otherHalf(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false,
                                      false);
}
__device__ __forceinline__ float otherHalf(float v) {
  return __builtin_bit_cast(float, otherHalf(__builtin_bit_cast(uint32_t, v)));
}

/// Two probabilities as F16, rounded to nearest: rounding toward zero would
/// bias the products below the F32 row sums they are divided by.
__device__ __forceinline__ uint32_t packHalves(float a, float b) {
  return static_cast<uint32_t>(__half_as_ushort(__float2half_rn(a))) |
         (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(b))) << 16);
}
#endif

/// The position of key k (of 16) in a value fragment: the even keys, then
/// the odd ones.
__device__ __forceinline__ int keySlot(int k) { return (k & 1) * 8 + (k >> 1); }

template <int D, int DV, int KeyTile, int Waves, int Split>
__global__ void __launch_bounds__(Waves *kWarp)
    transposedAttentionKernel(const float *__restrict__ query,
                              const __half *__restrict__ keys,
                              const __half *__restrict__ values,
                              const __half *__restrict__ mask,
                              const float *__restrict__ sinks,
                              const int64_t *__restrict__ writtenRows,
                              float *__restrict__ output,
                              float *__restrict__ partial,
                              float2 *__restrict__ partialMeta, int keySplits,
                              int queryTokens, int queryHeads, int kvHeads,
                              int groupRatio, int capacity, int liveKeys,
                              int writtenRowCount, int valueWidth,
                              int maskBatches, float scale) {
#if defined(HIP_TOKEN_MAJOR_GQA_WMMA)
  constexpr int kThreads = Waves * kWarp;
  // `Split` waves share 16 rows, each taking a 1 / Split part of the head's
  // columns: its part of the scores' products (the parts summed through
  // shared memory, in one order, so that the waves' softmaxes agree) and of
  // the output.
  constexpr int kRowGroups = Waves / Split;
  constexpr int kBlockRows = kRowGroups * 16;
  constexpr int kSubTiles = KeyTile / 16;
  // A part's steps of 16 key columns (the scores) and of 16 value columns
  // (the output).
  constexpr int kSteps = D / 16 / Split;
  constexpr int vSteps = DV / 16 / Split;
  static_assert(Waves % Split == 0 && D / 16 % Split == 0 &&
                    DV / 16 % Split == 0 && DV <= D,
                "bad split");
  constexpr int kStride = D + kPad;
  constexpr int vStride = KeyTile + kPad;
  constexpr int kChunks = KeyTile * (D / 8) / kThreads;
  // Mask chunks of 8 keys of a token; a block has at most kBlockRows tokens.
  constexpr int kMaskChunkRow = KeyTile / 8;
  constexpr int kMaskChunks =
      (kBlockRows * kMaskChunkRow + kThreads - 1) / kThreads;
  static_assert(KeyTile * (D / 8) % kThreads == 0 &&
                    kThreads % kMaskChunkRow == 0,
                "bad tile");
  static_assert(D / Split <= 128,
                "a part's queries and outputs are a wave's registers");
  __shared__ __align__(16) _Float16 kTile[KeyTile * kStride];
  __shared__ __align__(16) _Float16 vTile[DV * vStride];
  __shared__ uint16_t maskTile[kBlockRows * KeyTile];
  __shared__ float partials[Split > 1 ? Waves * kSubTiles * 8 * kWarp : 1];
  __shared__ int keyEndShared;
  __shared__ int flags[Waves];

  const int thread = threadIdx.x;
  const int lane = thread % kWarp;
  const int wave = thread / kWarp;
  const int rowGroup = wave % kRowGroups;
  const int part = wave / kRowGroups;
  // The part's first key column and first value column.
  const int column0 = part * (D / Split);
  const int vColumn0 = part * (DV / Split);
  const int64_t sequence = blockIdx.z;
  // Block x: the key tiles split x % keySplits takes, of KV head
  // (x / keySplits) % kvHeads and row block x / keySplits / kvHeads. A row
  // block's KV heads are dispatched together, so the blocks running at once
  // read whole rows of the token-major cache (every head's columns of a key)
  // rather than one head's columns at the cache's row stride, which the L2
  // keeps little of: each row block would then read its keys from memory
  // again.
  const int split = blockIdx.x % keySplits;
  const int kvHead = blockIdx.x / keySplits % kvHeads;
  const int row0 = blockIdx.x / keySplits / kvHeads * kBlockRows;
  const int groupRows = queryTokens * groupRatio;

  if (thread == 0)
    keyEndShared = 0;
  __syncthreads();
  int keyEnd = liveKeys;
  if (writtenRows) {
    int highest = 0;
    for (int i = thread; i < writtenRowCount; i += kThreads) {
      const int64_t row = writtenRows[i];
      if (row >= 0 && row + 1 > highest)
        highest = static_cast<int>(row + 1);
    }
    atomicMax(&keyEndShared, highest);
    __syncthreads();
    keyEnd = min(liveKeys, keyEndShared);
  }

  // This lane's query row (both halves of the wave hold the same rows), its
  // part's queries scaled into base 2, as B fragments.
  const int flat = row0 + rowGroup * 16 + lane % 16;
  const int rowToken = flat < groupRows ? flat / groupRatio : -1;
  Half16 queryFragments[kSteps];
  {
    const float *q = nullptr;
    if (rowToken >= 0) {
      const int head = kvHead * groupRatio + flat % groupRatio;
      q = query + ((sequence * queryTokens + rowToken) * queryHeads + head) * D +
          column0;
    }
    const float qScale = scale * kLog2e;
#pragma unroll
    for (int step = 0; step < kSteps; ++step)
#pragma unroll
      for (int i = 0; i < 16; i += 4) {
        const float4 v = q ? *reinterpret_cast<const float4 *>(q + step * 16 + i)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
        queryFragments[step][i] = static_cast<_Float16>(v.x * qScale);
        queryFragments[step][i + 1] = static_cast<_Float16>(v.y * qScale);
        queryFragments[step][i + 2] = static_cast<_Float16>(v.z * qScale);
        queryFragments[step][i + 3] = static_cast<_Float16>(v.w * qScale);
      }
  }

  const __half *maskBase =
      mask + (sequence % maskBatches) * static_cast<int64_t>(queryTokens) *
                 capacity;
  const __half *keyBase = keys + sequence * capacity * kvHeads * D +
                          static_cast<int64_t>(kvHead) * D;
  const __half *valueBase = values + sequence * capacity * kvHeads * valueWidth +
                            static_cast<int64_t>(kvHead) * valueWidth;
  const int firstToken = row0 / groupRatio;
  const int tokens =
      min(queryTokens - 1,
          (min(row0 + kBlockRows, groupRows) - 1) / groupRatio) -
      firstToken + 1;

  float rowMax = -INFINITY, rowSum = 0.f;
  Float8 out[vSteps];
#pragma unroll
  for (int d = 0; d < vSteps; ++d)
    out[d] = Float8{};

  // Chunk i of this thread: 8 values of key k, columns c. Where the threads
  // divide a tile's rows evenly into pairs of chunks, a thread's chunks pair
  // keys k and k + 2, whose value slots are adjacent; otherwise chunk i is
  // the tile's (thread + i * kThreads)-th in row order.
  constexpr int rowChunks = D / 8;
  constexpr bool kPairedChunks =
      kThreads % rowChunks == 0 && KeyTile * rowChunks % (2 * kThreads) == 0;
  constexpr int keyGroups = kThreads / rowChunks;
  const int keyStride = kvHeads * D;
  const int valueStride = kvHeads * valueWidth;
  const int group = thread / rowChunks;
  const auto chunkKey = [&](int i) {
    if constexpr (kPairedChunks) {
      const int pair = i / 2, second = i % 2;
      const int g = group + pair * keyGroups;
      return (g / 2) * 4 + g % 2 + 2 * second;
    } else {
      return (thread + i * kThreads) / rowChunks;
    }
  };
  const auto chunkColumnOf = [&](int i) {
    if constexpr (kPairedChunks)
      return (thread % rowChunks) * 8;
    else
      return (thread + i * kThreads) % rowChunks * 8;
  };
  // A tile below keyEnd (all but the last) reads without bounds.
  const auto loadRows = [&](const __half *base, int rowStride, int key0,
                            bool whole, uint4 (&chunks)[kChunks]) {
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      const int k = chunkKey(i);
      const uint4 *p = reinterpret_cast<const uint4 *>(
          base + ((key0 + k) * rowStride + chunkColumnOf(i)));
      if (whole)
        chunks[i] = *p;
      else
        chunks[i] = key0 + k < keyEnd ? *p : make_uint4(0, 0, 0, 0);
    }
  };
  // Mask chunk i of this thread: token thread / kMaskChunkRow + i
  // kThreads / kMaskChunkRow, keys from (thread % kMaskChunkRow) 8; keys past
  // keyEnd are removed. Rows of 8-aligned keys read 16 bytes at a time.
  const bool alignedMask = capacity % 8 == 0;
  const int maskKey = (thread % kMaskChunkRow) * 8;
  const auto maskToken = [&](int i) {
    return thread / kMaskChunkRow + i * (kThreads / kMaskChunkRow);
  };
  const auto loadMask = [&](int key0, bool whole,
                            uint4 (&entries)[kMaskChunks]) {
#pragma unroll
    for (int i = 0; i < kMaskChunks; ++i) {
      const int t = maskToken(i);
      entries[i] = make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);
      if (t >= tokens)
        continue;
      const __half *row = maskBase +
                          static_cast<int64_t>(firstToken + t) * capacity +
                          key0 + maskKey;
      if (whole && alignedMask) {
        entries[i] = *reinterpret_cast<const uint4 *>(row);
      } else {
        uint16_t h[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
          h[j] = key0 + maskKey + j < keyEnd ? __half_as_ushort(row[j])
                                             : kMinusInfinity;
        entries[i] = make_uint4(h[0] | (uint32_t(h[1]) << 16),
                                h[2] | (uint32_t(h[3]) << 16),
                                h[4] | (uint32_t(h[5]) << 16),
                                h[6] | (uint32_t(h[7]) << 16));
      }
    }
  };

  // Value unit i of this thread: keys s 16 + p + 2 U h + 2 m (m < U) of key
  // group g = (s, p, h), columns 8 c - their value slots are adjacent, so the
  // unit transposes into 2 U-byte rows of the value tile. Four keys a unit
  // where the threads have that many units, else two.
  constexpr int U = (KeyTile / 4) * (DV / 8) % kThreads == 0 ? 4 : 2;
  constexpr int valueGroups = KeyTile / U;
  constexpr int kUnits = valueGroups * (DV / 8) / kThreads;
  static_assert(valueGroups * (DV / 8) % kThreads == 0, "bad value tile");
  const auto unitKey = [&](int i, int m) {
    const int g = (thread + i * kThreads) % valueGroups;
    const int q = g % (16 / U);
    return (g / (16 / U)) * 16 + (q % 2) + 2 * U * (q / 2) + 2 * m;
  };
  const auto unitColumn = [&](int i) {
    return ((thread + i * kThreads) / valueGroups) * 8;
  };
  const auto loadValues = [&](int key0, bool whole,
                              uint4 (&units)[kUnits][U]) {
#pragma unroll
    for (int i = 0; i < kUnits; ++i)
#pragma unroll
      for (int m = 0; m < U; ++m) {
        const int k = unitKey(i, m);
        const uint4 *p = reinterpret_cast<const uint4 *>(
            valueBase + ((key0 + k) * valueStride + unitColumn(i)));
        if (whole)
          units[i][m] = *p;
        else
          units[i][m] = key0 + k < keyEnd ? *p : make_uint4(0, 0, 0, 0);
      }
  };
  uint4 keyChunks[kChunks], valueChunks[kUnits][U];
  uint4 maskEntries[kMaskChunks];
  const auto loadTile = [&](int key0) {
    if (key0 + KeyTile <= keyEnd) {
      loadRows(keyBase, keyStride, key0, true, keyChunks);
      loadValues(key0, true, valueChunks);
      loadMask(key0, true, maskEntries);
    } else {
      loadRows(keyBase, keyStride, key0, false, keyChunks);
      loadValues(key0, false, valueChunks);
      loadMask(key0, false, maskEntries);
    }
  };
  const int firstKey = split * KeyTile;
  loadTile(firstKey);
  for (int key0 = firstKey; key0 < keyEnd; key0 += keySplits * KeyTile) {
    const int next = key0 + keySplits * KeyTile;
    // Whether any entry keeps a key (bit 0) and whether any is not zero (bit
    // 1, the scores need the mask added).
    bool seen = false, masked = false;
#pragma unroll
    for (int i = 0; i < kMaskChunks; ++i) {
      if (maskToken(i) >= tokens)
        continue;
      const uint32_t *w = reinterpret_cast<const uint32_t *>(&maskEntries[i]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        seen |= w[j] != 0xFC00FC00u;
        masked |= (w[j] & 0x7fff7fffu) != 0;
      }
    }
    const int waveFlags = (__any(seen) ? 1 : 0) | (__any(masked) ? 2 : 0);
    if (lane == 0)
      flags[wave] = waveFlags;
#pragma unroll
    for (int i = 0; i < kMaskChunks; ++i)
      if (maskToken(i) < kBlockRows)
        *reinterpret_cast<uint4 *>(maskTile + maskToken(i) * KeyTile + maskKey) =
            maskEntries[i];
#pragma unroll
    for (int i = 0; i < kChunks; ++i)
      *reinterpret_cast<uint4 *>(kTile + chunkKey(i) * kStride +
                                 chunkColumnOf(i)) = keyChunks[i];
#pragma unroll
    for (int i = 0; i < kUnits; ++i) {
      const int k = unitKey(i, 0);
      const int slot = (k & ~15) + keySlot(k & 15);
      const uint32_t *w[U];
#pragma unroll
      for (int m = 0; m < U; ++m)
        w[m] = reinterpret_cast<const uint32_t *>(&valueChunks[i][m]);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        // Halves j of keys m = 0, 1 (and m = 2, 3): v_perm selector bytes of
        // the low (0x0504 of src1 / 0x0100 of src0) or high halves.
        const uint32_t sel = (j & 1) ? 0x07060302u : 0x05040100u;
        _Float16 *dst = vTile + (unitColumn(i) + j) * vStride + slot;
        const uint32_t x = __builtin_amdgcn_perm(w[1][j / 2], w[0][j / 2], sel);
        if constexpr (U == 4)
          *reinterpret_cast<uint2 *>(dst) =
              make_uint2(x, __builtin_amdgcn_perm(w[3][j / 2], w[2][j / 2], sel));
        else
          *reinterpret_cast<uint32_t *>(dst) = x;
      }
    }
    if (next < keyEnd)
      loadTile(next);
    __syncthreads();
    int blockFlags = 0;
#pragma unroll
    for (int w = 0; w < Waves; ++w)
      blockFlags |= flags[w];
    if (blockFlags & 1) {
      // S^T: lane holds its row's scores of keys s * 16 + 2 e + lane / 16.
      Float8 scores[kSubTiles];
#pragma unroll
      for (int s = 0; s < kSubTiles; ++s) {
        scores[s] = Float8{};
#pragma unroll
        for (int step = 0; step < kSteps; ++step)
          scores[s] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              loadFragment(kTile + (s * 16 + lane % 16) * kStride + column0 +
                           step * 16),
              queryFragments[step], scores[s]);
      }
      if constexpr (Split > 1) {
#pragma unroll
        for (int s = 0; s < kSubTiles; ++s)
#pragma unroll
          for (int e = 0; e < 8; ++e)
            partials[((wave * kSubTiles + s) * 8 + e) * kWarp + lane] =
                scores[s][e];
        __syncthreads();
#pragma unroll
        for (int s = 0; s < kSubTiles; ++s)
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            float total = 0.f;
#pragma unroll
            for (int p = 0; p < Split; ++p)
              total += partials[(((p * kRowGroups + rowGroup) * kSubTiles + s) *
                                     8 +
                                 e) *
                                    kWarp +
                                lane];
            scores[s][e] = total;
          }
      }
      if (blockFlags & 2) {
#pragma unroll
        for (int s = 0; s < kSubTiles; ++s)
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            float m = -INFINITY;
            if (rowToken >= 0) {
              __half_raw raw;
              raw.x = maskTile[(rowToken - firstToken) * KeyTile + s * 16 +
                               2 * e + lane / 16];
              m = __half2float(__half(raw));
            }
            scores[s][e] = fmaf(m, kLog2e, scores[s][e]);
          }
      } else if (rowToken < 0) {
#pragma unroll
        for (int s = 0; s < kSubTiles; ++s)
          scores[s] = Float8{} - INFINITY;
      }
      float tileMax = scores[0][0];
#pragma unroll
      for (int s = 0; s < kSubTiles; ++s)
#pragma unroll
        for (int e = 0; e < 8; ++e)
          tileMax = fmaxf(tileMax, scores[s][e]);
      tileMax = fmaxf(tileMax, otherHalf(tileMax));
      const float newMax = fmaxf(rowMax, tileMax);
      // A row no key has reached yet keeps zeros.
      const float base = newMax == -INFINITY ? 0.f : newMax;
      const float rescale = __builtin_amdgcn_exp2f(rowMax - base);
      float tileSum = 0.f;
      uint32_t packed[kSubTiles][4];
#pragma unroll
      for (int s = 0; s < kSubTiles; ++s) {
        float p[8];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          p[e] = __builtin_amdgcn_exp2f(scores[s][e] - base);
          tileSum += p[e];
        }
#pragma unroll
        for (int e = 0; e < 4; ++e)
          packed[s][e] = packHalves(p[2 * e], p[2 * e + 1]);
      }
      tileSum += otherHalf(tileSum);
      rowSum = rowSum * rescale + tileSum;
      if (__any(newMax != rowMax)) {
#pragma unroll
        for (int d = 0; d < vSteps; ++d)
          out[d] *= rescale;
      }
      rowMax = newMax;

      // O^T += V^T P^T, 16 keys a step: the fragment is the even keys (the
      // first half's) then the odd ones (the second half's).
      const bool firstHalf = lane < 16;
#pragma unroll
      for (int s = 0; s < kSubTiles; ++s) {
        U32x8 p;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const uint32_t mine = packed[s][e];
          const uint32_t other = otherHalf(mine);
          p[e] = firstHalf ? mine : other;
          p[e + 4] = firstHalf ? other : mine;
        }
        const Half16 b = __builtin_bit_cast(Half16, p);
#pragma unroll
        for (int d = 0; d < vSteps; ++d)
          out[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
              loadFragment(vTile + (vColumn0 + d * 16 + lane % 16) * vStride +
                           s * 16),
              b, out[d]);
      }
    }
    __syncthreads();
  }

  if (rowToken < 0)
    return;
  const int head = kvHead * groupRatio + flat % groupRatio;
  if (keySplits > 1) {
    // This split's unnormalized sum and its (max, sum), the max in natural
    // log units, as the tile kernel's parallel blocks leave theirs; a split
    // with no visible key leaves zeros and (-inf, 0).
    const int64_t row =
        ((sequence * queryTokens + rowToken) * queryHeads + head) * keySplits +
        split;
    float *dst = partial + row * DV + vColumn0 + lane / 16;
#pragma unroll
    for (int d = 0; d < vSteps; ++d)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        dst[d * 16 + 2 * e] = out[d][e];
    if (part == 0 && lane < 16)
      partialMeta[row] = make_float2(rowMax / kLog2e, rowSum);
    return;
  }
  float l = rowSum;
  float factor = 1.f;
  if (sinks) {
    const float sink = sinks[head] * kLog2e;
    const float newMax = fmaxf(rowMax, sink);
    factor = rowMax == -INFINITY ? 0.f : __builtin_amdgcn_exp2f(rowMax - newMax);
    l = l * factor + __builtin_amdgcn_exp2f(sink - newMax);
  }
  const float inverse = l > 0.f ? factor / l : 0.f;
  float *dst = output +
               ((sequence * queryTokens + rowToken) * queryHeads + head) * DV +
               vColumn0 + lane / 16;
#pragma unroll
  for (int d = 0; d < vSteps; ++d)
#pragma unroll
    for (int e = 0; e < 8; ++e)
      dst[d * 16 + 2 * e] = out[d][e] * inverse;
#endif
}

// A key split's minimum tiles: fewer leave its block mostly the work of
// starting and of its share of the merge.
constexpr int kMinTilesPerSplit = 2;
// Blocks a multiprocessor should have for a launch to fill the device.
constexpr int kBlocksPerMultiprocessor = 4;

int multiprocessorCount() {
  static int cached = -1;
  if (cached < 0) {
    int device = 0, count = 0;
    cached = hipGetDevice(&device) == hipSuccess &&
                     hipDeviceGetAttribute(&count,
                                           hipDeviceAttributeMultiprocessorCount,
                                           device) == hipSuccess
                 ? count
                 : 0;
  }
  return cached;
}

/// The instantiation's shape: key tile, rows a block, and the key splits a
/// call's blocks take - one, unless its row blocks are too few to fill the
/// device, then as many as fill it, of whole tiles of the capacity, up to the
/// most the merge reads. A function of the call's static shape, so that a
/// replayed step keeps its grid.
struct WmmaShape {
  int keyTile = 0;
  int blockRows = 0;
  int keySplits = 1;
};

template <int KeyTile, int Waves, int Split>
WmmaShape wmmaShapeOf(const TileAttentionArgs &a) {
  WmmaShape shape;
  shape.keyTile = KeyTile;
  shape.blockRows = Waves / Split * kTileRows;
  const int64_t rows = a.queryTokens * (a.queryHeads / a.kvHeads);
  const int64_t blocks = (rows + shape.blockRows - 1) / shape.blockRows *
                         a.kvHeads * a.batchCount;
  const int64_t target =
      static_cast<int64_t>(multiprocessorCount()) * kBlocksPerMultiprocessor;
  if (blocks >= target)
    return shape;
  const int64_t tiles = (a.cacheCapacity + KeyTile - 1) / KeyTile;
  const int64_t splits =
      std::min<int64_t>({(target + blocks - 1) / blocks,
                         tiles / kMinTilesPerSplit, kMaxCombinedSplits});
  shape.keySplits = static_cast<int>(std::max<int64_t>(1, splits));
  return shape;
}

/// Calls `visit` with the instantiation (D, DV, KeyTile, Waves, Split) that
/// takes the call's widths.
template <typename Visitor>
int visitWmma(const TileAttentionArgs &a, Visitor &&visit) {
  if (a.headDimension == 320)
    return visit(std::integral_constant<int, 320>{},
                 std::integral_constant<int, 256>{},
                 std::integral_constant<int, 32>{},
                 std::integral_constant<int, 8>{},
                 std::integral_constant<int, 4>{});
  switch (a.headDimension) {
  case 64:
    return visit(std::integral_constant<int, 64>{},
                 std::integral_constant<int, 64>{},
                 std::integral_constant<int, 32>{},
                 std::integral_constant<int, 4>{},
                 std::integral_constant<int, 1>{});
  case 128:
    return visit(std::integral_constant<int, 128>{},
                 std::integral_constant<int, 128>{},
                 std::integral_constant<int, 32>{},
                 std::integral_constant<int, 4>{},
                 std::integral_constant<int, 1>{});
  case 256:
    return visit(std::integral_constant<int, 256>{},
                 std::integral_constant<int, 256>{},
                 std::integral_constant<int, 32>{},
                 std::integral_constant<int, 8>{},
                 std::integral_constant<int, 2>{});
  default:
    return visit(std::integral_constant<int, 512>{},
                 std::integral_constant<int, 512>{},
                 std::integral_constant<int, 16>{},
                 std::integral_constant<int, 8>{},
                 std::integral_constant<int, 4>{});
  }
}

WmmaShape wmmaShape(const TileAttentionArgs &a) {
  WmmaShape shape;
  visitWmma(a, [&](auto, auto, auto keyTile, auto waves, auto split) {
    shape = wmmaShapeOf<decltype(keyTile)::value, decltype(waves)::value,
                        decltype(split)::value>(a);
    return 0;
  });
  return shape;
}

size_t splitBytes(const TileAttentionArgs &a, const WmmaShape &shape) {
  if (shape.keySplits <= 1)
    return 0;
  const int64_t rows = a.batchCount * a.queryTokens * a.queryHeads;
  return static_cast<size_t>(rows) * shape.keySplits *
         (a.valueDimension * sizeof(float) + sizeof(float2));
}

template <int D, int DV, int KeyTile, int Waves, int Split>
int launchTransposed(const TileAttentionArgs &a, const WmmaShape &shape) {
  const int64_t ratio = a.queryHeads / a.kvHeads;
  const int64_t rows = a.queryTokens * ratio;
  const int64_t rowBlocks = (rows + shape.blockRows - 1) / shape.blockRows;
  float *parts = nullptr;
  float2 *meta = nullptr;
  if (shape.keySplits > 1) {
    parts = static_cast<float *>(a.scratch);
    meta = reinterpret_cast<float2 *>(
        parts + a.batchCount * a.queryTokens * a.queryHeads * shape.keySplits *
                    DV);
  }
  const dim3 grid(
      static_cast<unsigned>(rowBlocks * shape.keySplits * a.kvHeads), 1,
      static_cast<unsigned>(a.batchCount));
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      (transposedAttentionKernel<D, DV, KeyTile, Waves, Split>), grid,
      dim3(Waves * kWarp), 0, a.stream, a.query, a.keyCache, a.valueCache,
      a.mask, a.sinks, a.writtenRows, a.output, parts, meta, shape.keySplits,
      static_cast<int>(a.queryTokens), static_cast<int>(a.queryHeads),
      static_cast<int>(a.kvHeads), static_cast<int>(ratio),
      static_cast<int>(a.cacheCapacity),
      static_cast<int>(std::min<int64_t>(a.liveKeys, a.cacheCapacity)),
      static_cast<int>(a.writtenRowCount), static_cast<int>(a.valueWidth),
      static_cast<int>(std::max<int64_t>(a.maskBatchCount, 1)), a.scale);
  if (hipError_t status = hipGetLastError())
    return static_cast<int>(status);
  if (shape.keySplits <= 1)
    return 0;
  return launchSplitCombine(a, parts, meta, shape.keySplits, KeyTile);
}

bool wmmaDevice() {
  static int cached = -1;
  if (cached < 0) {
    int device = 0;
    hipDeviceProp_t properties{};
    cached = hipGetDevice(&device) == hipSuccess &&
             hipGetDeviceProperties(&properties, device) == hipSuccess &&
             properties.warpSize == kWarp &&
             std::strncmp(properties.gcnArchName, "gfx11", 5) == 0 &&
             std::strncmp(properties.gcnArchName, "gfx117", 6) != 0;
  }
  return cached == 1;
}

bool wmmaTakes(const TileAttentionArgs &a) {
  return a.mask && wmmaWidths(a.headDimension, a.valueDimension) &&
         a.valueWidth % 8 == 0 &&
         a.queryTokens * (a.queryHeads / a.kvHeads) <= INT32_MAX &&
         a.cacheCapacity * a.kvHeads *
                 std::max(a.headDimension, a.valueWidth) <=
             INT32_MAX &&
         a.cacheCapacity * a.queryTokens <= INT32_MAX &&
         a.batchCount <= 65535 &&
         (a.queryTokens * (a.queryHeads / a.kvHeads) + 15) / 16 *
                 kMaxCombinedSplits * a.kvHeads <=
             INT32_MAX &&
         wmmaDevice();
}

} // namespace

bool wmmaWidths(int64_t keyWidth, int64_t valueWidth) {
  return (keyWidth == valueWidth &&
          (keyWidth == 64 || keyWidth == 128 || keyWidth == 256 ||
           keyWidth == 512)) ||
         (keyWidth == 320 && valueWidth == 256);
}

bool wmmaAttentionTakes(const TileAttentionArgs &a) { return wmmaTakes(a); }

size_t wmmaAttentionScratchBytes(const TileAttentionArgs &a) {
  return wmmaTakes(a) ? splitBytes(a, wmmaShape(a)) : 0;
}

int launchWmmaAttention(const TileAttentionArgs &a) {
  if (!wmmaAttentionTakes(a))
    return kTileUnsupported;
  const WmmaShape shape = wmmaShape(a);
  // A caller's scratch too small for the splits: the tile kernel takes it.
  if (shape.keySplits > 1 &&
      (!a.scratch || a.scratchBytes < splitBytes(a, shape)))
    return kTileUnsupported;
  return visitWmma(a, [&](auto d, auto dv, auto keyTile, auto waves,
                          auto split) {
    return launchTransposed<decltype(d)::value, decltype(dv)::value,
                            decltype(keyTile)::value, decltype(waves)::value,
                            decltype(split)::value>(a, shape);
  });
}

} // namespace token_major_gqa
