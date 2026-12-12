/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip_token_major_gqa for a step of many query tokens (a prompt) on RDNA3's
// matrix cores (WMMA): flash attention whose score and value products are
// 16x16x16 F16 tiles accumulated in F32.
//
// A block takes 64 query rows - (token, head) pairs of one KV head's group,
// head fastest - of one sequence and walks the keys 32 at a time. Its eight
// waves pair up over 16 rows, each wave taking half of the head's columns:
// its half of the rows' queries (scaled, F16) in registers, its half of the
// scores' products (the pair's halves added through shared memory), the
// rows' online softmax, and its half of the output's columns. That leaves a
// wave registers for the next tile's keys, values and mask entries, read a
// tile ahead. The key tile is stored in shared memory as read, the value
// tile transposed. A tile the mask removes for every token of the block takes no
// products (a sparse attention's mask keeps only picked cells; a causal one,
// the keys up to the block's last token).

#include "token_major_gqa_tile.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace token_major_gqa {
namespace {

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
#define HIP_TOKEN_MAJOR_GQA_WMMA 1
#endif

typedef _Float16 Half8 __attribute__((ext_vector_type(8)));
typedef _Float16 Half16 __attribute__((ext_vector_type(16)));
typedef float Float8 __attribute__((ext_vector_type(8)));

constexpr int kWarp = 32;
constexpr int kTileRows = 16;
// Shared rows padded by 16 bytes, so that the 16 lanes reading a fragment's
// rows find different banks.
constexpr int kPad = 8;
constexpr uint16_t kMinusInfinity = 0xFC00;

/// Sixteen F16 values from 16-byte aligned shared memory.
__device__ __forceinline__ Half16 load16(const _Float16 *p) {
  const Half8 low = *reinterpret_cast<const Half8 *>(p);
  const Half8 high = *reinterpret_cast<const Half8 *>(p + 8);
  return __builtin_shufflevector(low, high, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
                                 11, 12, 13, 14, 15);
}

__device__ __forceinline__ float halfToFloat(uint16_t bits) {
  __half_raw raw;
  raw.x = bits;
  return __half2float(__half(raw));
}

// The instantiation: D the head width, KeyTile the keys a step (32 or 64),
// RowWaves the pairs of waves a block (its query rows 16 RowWaves).
template <int D, int KeyTile, int RowWaves>
__global__ void __launch_bounds__(2 * RowWaves * kWarp)
    wmmaAttentionKernel(const float *__restrict__ query,
                        const __half *__restrict__ keys,
                        const __half *__restrict__ values,
                        const __half *__restrict__ mask,
                        const float *__restrict__ sinks,
                        const int64_t *__restrict__ writtenRows,
                        float *__restrict__ output, int queryTokens,
                        int queryHeads, int kvHeads, int groupRatio,
                        int capacity, int liveKeys, int writtenRowCount,
                        int valueWidth, int maskBatches, float scale) {
#if defined(HIP_TOKEN_MAJOR_GQA_WMMA)
  constexpr int kRowWaves = RowWaves;
  constexpr int kWaves = 2 * kRowWaves;
  constexpr int kThreads = kWaves * kWarp;
  constexpr int kBlockRows = kRowWaves * kTileRows;
  constexpr int kKeyTile = KeyTile;
  // The key step's 16-key column tiles.
  constexpr int kSubTiles = KeyTile / 16;
  constexpr int kStride = D + kPad;
  constexpr int vStride = kKeyTile + kPad;
  constexpr int pStride = kKeyTile + kPad;
  // A wave's half of the output columns, in 16-column tiles.
  constexpr int outTiles = D / 32;
  // Each thread's 16-byte chunks of a key or value tile, and mask entries of
  // the block's tokens (at most kBlockRows of them).
  constexpr int kChunks = kKeyTile * (D / 8) / kThreads;
  constexpr int kMaskEntries = kBlockRows * kKeyTile / kThreads;
  static_assert(kKeyTile * (D / 8) % kThreads == 0, "bad tile");
  // The keys' and the values' tiles share one buffer: the values are stored
  // once every wave has its scores.
  constexpr int tileElements =
      kKeyTile * kStride > D * vStride ? kKeyTile * kStride : D * vStride;
  constexpr int partialElements =
      kWaves * kSubTiles * 8 * kWarp * sizeof(float) / sizeof(_Float16);
  constexpr int kvElements =
      tileElements > partialElements ? tileElements : partialElements;
  // The tile buffer also carries the pair's partial scores, between the
  // key products and the value tile.
  static_assert(kvElements * sizeof(_Float16) >=
                    kWaves * kSubTiles * 8 * kWarp * sizeof(float),
                "the tile buffer holds the partial scores");
  __shared__ __align__(16) _Float16 kvTile[kvElements];
  __shared__ __align__(16) _Float16 pTile[kRowWaves][kTileRows * pStride];
  __shared__ uint16_t maskTile[kBlockRows * kKeyTile];
  __shared__ int keyEndShared;

  const int thread = threadIdx.x;
  const int lane = thread % kWarp;
  const int wave = thread / kWarp;
  const int rowWave = wave % kRowWaves;
  const int columnHalf = wave / kRowWaves;
  const int64_t sequence = blockIdx.z;
  const int kvHead = blockIdx.y;
  const int row0 = blockIdx.x * kBlockRows;
  const int groupRows = queryTokens * groupRatio;

  // The keys any query of the step can see: up to the highest row the cache
  // update wrote, else the live keys.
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

  // This wave's half of its rows' queries, scaled, F16, as the A fragments
  // of the score products: lane l holds row l % 16.
  constexpr int halfSteps = D / 32;
  Half16 queryFragments[halfSteps];
  {
    const int flat = row0 + rowWave * kTileRows + lane % 16;
    const float *q = nullptr;
    if (flat < groupRows) {
      const int t = flat / groupRatio;
      const int head = kvHead * groupRatio + flat % groupRatio;
      q = query + ((sequence * queryTokens + t) * queryHeads + head) * D +
          columnHalf * (D / 2);
    }
#pragma unroll
    for (int step = 0; step < halfSteps; ++step)
#pragma unroll
      for (int i = 0; i < 16; i += 4) {
        const float4 v = q ? *reinterpret_cast<const float4 *>(q + step * 16 + i)
                           : make_float4(0.f, 0.f, 0.f, 0.f);
        queryFragments[step][i] = static_cast<_Float16>(v.x * scale);
        queryFragments[step][i + 1] = static_cast<_Float16>(v.y * scale);
        queryFragments[step][i + 2] = static_cast<_Float16>(v.z * scale);
        queryFragments[step][i + 3] = static_cast<_Float16>(v.w * scale);
      }
  }

  const __half *maskBase =
      mask + (sequence % maskBatches) * static_cast<int64_t>(queryTokens) *
                 capacity;
  const int64_t keyRowStride = static_cast<int64_t>(kvHeads) * D;
  const int64_t valueRowStride = static_cast<int64_t>(kvHeads) * valueWidth;
  const __half *keyBase = keys + sequence * capacity * keyRowStride +
                          static_cast<int64_t>(kvHead) * D;
  const __half *valueBase = values + sequence * capacity * valueRowStride +
                            static_cast<int64_t>(kvHead) * valueWidth;
  const int firstToken = row0 / groupRatio;
  const int tokens =
      min(queryTokens - 1,
          (min(row0 + kBlockRows, groupRows) - 1) / groupRatio) -
      firstToken + 1;

  // This lane's rows 2 e + lane / 16 of the wave's 16, and their tokens.
  int rowToken[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const int flat = row0 + rowWave * kTileRows + 2 * e + lane / 16;
    rowToken[e] = flat < groupRows ? flat / groupRatio : -1;
  }
  float rowMax[8], rowSum[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    rowMax[e] = -INFINITY;
    rowSum[e] = 0.f;
  }
  Float8 out[outTiles];
#pragma unroll
  for (int d = 0; d < outTiles; ++d)
    out[d] = Float8{};

  // Chunk i of this thread: 8 values of a key's row. Key tiles go to shared
  // memory as read, lanes along a row; value tiles transposed, lanes along
  // the keys so that their stores fall in different banks. The launcher
  // keeps every offset within 32 bits.
  constexpr int rowChunks = D / 8;
  static_assert(kThreads % rowChunks == 0 && kThreads % kKeyTile == 0,
                "bad chunking");
  const auto chunkOf = [&](int i, bool transposed, int &k, int &c) {
    if (transposed) {
      k = thread % kKeyTile;
      c = (thread / kKeyTile + i * (kThreads / kKeyTile)) * 8;
    } else {
      k = thread / rowChunks + i * (kThreads / rowChunks);
      c = (thread % rowChunks) * 8;
    }
  };
  const int keyStrideElements = kvHeads * D;
  const int valueStrideElements = kvHeads * valueWidth;
  const auto loadRows = [&](const __half *base, int rowStride, int key0,
                            bool transposed, uint4 (&chunks)[kChunks]) {
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      int k, c;
      chunkOf(i, transposed, k, c);
      chunks[i] = make_uint4(0, 0, 0, 0);
      if (key0 + k < keyEnd)
        chunks[i] = *reinterpret_cast<const uint4 *>(
            base + ((key0 + k) * rowStride + c));
    }
  };
  // Mask entry i of this thread: token thread / 32 + 8 i, key thread % 32.
  const __half *maskThread =
      maskBase + static_cast<int64_t>(firstToken + thread / kKeyTile) *
                     capacity +
                 thread % kKeyTile;
  const auto loadMask = [&](int key0, uint16_t (&entries)[kMaskEntries]) {
#pragma unroll
    for (int i = 0; i < kMaskEntries; ++i) {
      const int t = thread / kKeyTile + i * (kThreads / kKeyTile);
      entries[i] = kMinusInfinity;
      if (t < tokens && key0 + thread % kKeyTile < keyEnd)
        entries[i] = __half_as_ushort(
            maskThread[i * (kThreads / kKeyTile) * capacity + key0]);
    }
  };

  // Every tile's keys, values and mask entries are read a tile ahead.
  uint4 keyChunks[kChunks], valueChunks[kChunks];
  uint16_t maskEntries[kMaskEntries];
  loadRows(keyBase, keyStrideElements, 0, false, keyChunks);
  loadRows(valueBase, valueStrideElements, 0, true, valueChunks);
  loadMask(0, maskEntries);
  for (int key0 = 0; key0 < keyEnd; key0 += kKeyTile) {
    const int next = key0 + kKeyTile;
    bool seen = false;
#pragma unroll
    for (int i = 0; i < kMaskEntries; ++i)
      seen |= maskEntries[i] != kMinusInfinity;
    const bool live = __syncthreads_or(seen);
    if (live) {
#pragma unroll
      for (int i = 0; i < kMaskEntries; ++i)
        maskTile[thread + i * kThreads] = maskEntries[i];
#pragma unroll
      for (int i = 0; i < kChunks; ++i) {
        int k, c;
        chunkOf(i, false, k, c);
        *reinterpret_cast<uint4 *>(kvTile + k * kStride + c) = keyChunks[i];
      }
    }
    if (next < keyEnd) {
      loadRows(keyBase, keyStrideElements, next, false, keyChunks);
      loadMask(next, maskEntries);
    }
    if (!live) {
      if (next < keyEnd)
        loadRows(valueBase, valueStrideElements, next, true, valueChunks);
      continue;
    }
    __syncthreads();

    // This wave's half of the scores of its 16 rows against the 32 keys,
    // then the pair's halves added.
    Float8 scores[kSubTiles];
#pragma unroll
    for (int s = 0; s < kSubTiles; ++s)
      scores[s] = Float8{};
#pragma unroll
    for (int step = 0; step < halfSteps; ++step) {
      const int k0 = columnHalf * (D / 2) + step * 16;
#pragma unroll
      for (int s = 0; s < kSubTiles; ++s) {
        const Half16 b = load16(kvTile + (s * 16 + lane % 16) * kStride + k0);
        scores[s] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            queryFragments[step], b, scores[s]);
      }
    }
    __syncthreads();
    float *partials = reinterpret_cast<float *>(kvTile);
#pragma unroll
    for (int s = 0; s < kSubTiles; ++s)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        partials[((wave * kSubTiles + s) * 8 + e) * kWarp + lane] =
            scores[s][e];
    __syncthreads();
    const int partner = (wave + kRowWaves) % kWaves;
#pragma unroll
    for (int s = 0; s < kSubTiles; ++s)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        // Both waves add in the same order: the pair's softmax agrees.
        const float other =
            partials[((partner * kSubTiles + s) * 8 + e) * kWarp + lane];
        scores[s][e] = columnHalf == 0 ? scores[s][e] + other
                                       : other + scores[s][e];
      }

    // Mask, online softmax; the first wave of a pair stages the
    // probabilities in shared memory.
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      float value[kSubTiles];
#pragma unroll
      for (int s = 0; s < kSubTiles; ++s) {
        value[s] = -INFINITY;
        if (rowToken[e] >= 0)
          value[s] = scores[s][e] +
                     halfToFloat(maskTile[(rowToken[e] - firstToken) * kKeyTile +
                                          s * 16 + lane % 16]);
      }
      float tileMax = value[0];
#pragma unroll
      for (int s = 1; s < kSubTiles; ++s)
        tileMax = fmaxf(tileMax, value[s]);
#pragma unroll
      for (int offset = 8; offset > 0; offset >>= 1)
        tileMax = fmaxf(tileMax, __shfl_xor(tileMax, offset, kWarp));
      const float newMax = fmaxf(rowMax[e], tileMax);
      float rescale = 1.f;
      float p[kSubTiles] = {};
      if (newMax != -INFINITY) {
        rescale = expf(rowMax[e] - newMax);
#pragma unroll
        for (int s = 0; s < kSubTiles; ++s)
          p[s] = expf(value[s] - newMax);
      }
      float tileSum = 0.f;
#pragma unroll
      for (int s = 0; s < kSubTiles; ++s)
        tileSum += p[s];
#pragma unroll
      for (int offset = 8; offset > 0; offset >>= 1)
        tileSum += __shfl_xor(tileSum, offset, kWarp);
      rowSum[e] = rowSum[e] * rescale + tileSum;
      rowMax[e] = newMax;
#pragma unroll
      for (int d = 0; d < outTiles; ++d)
        out[d][e] *= rescale;
      if (columnHalf == 0) {
        const int r = 2 * e + lane / 16;
#pragma unroll
        for (int s = 0; s < kSubTiles; ++s)
          pTile[rowWave][r * pStride + s * 16 + lane % 16] =
              static_cast<_Float16>(p[s]);
      }
    }

    // The value tile, transposed ([d][key]), over the keys' once every wave
    // has its scores.
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
      int k, c;
      chunkOf(i, true, k, c);
      Half8 v;
      __builtin_memcpy(&v, &valueChunks[i], sizeof(v));
#pragma unroll
      for (int j = 0; j < 8; ++j)
        kvTile[(c + j) * vStride + k] = v[j];
    }
    if (next < keyEnd)
      loadRows(valueBase, valueStrideElements, next, true, valueChunks);
    __syncthreads();

    // The wave's half of its rows' columns += probabilities . values.
#pragma unroll
    for (int kk = 0; kk < kKeyTile; kk += 16) {
      const Half16 a = load16(&pTile[rowWave][(lane % 16) * pStride + kk]);
#pragma unroll
      for (int d = 0; d < outTiles; ++d) {
        const Half16 b = load16(
            kvTile + ((columnHalf * outTiles + d) * 16 + lane % 16) * vStride +
            kk);
        out[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, out[d]);
      }
    }
    __syncthreads();
  }

  // Normalized rows (a sink adds to the denominator); a row no key reaches
  // is zero.
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    if (rowToken[e] < 0)
      continue;
    const int flat = row0 + rowWave * kTileRows + 2 * e + lane / 16;
    const int head = kvHead * groupRatio + flat % groupRatio;
    const float m = rowMax[e];
    float l = rowSum[e];
    float factor = 1.f;
    if (sinks) {
      const float sink = sinks[head];
      const float newMax = fmaxf(m, sink);
      factor = m == -INFINITY ? 0.f : expf(m - newMax);
      l = l * factor + expf(sink - newMax);
    }
    const float inverse = l > 0.f ? factor / l : 0.f;
    float *dst = output +
                 ((sequence * queryTokens + rowToken[e]) * queryHeads + head) *
                     D +
                 columnHalf * (D / 2) + lane % 16;
#pragma unroll
    for (int d = 0; d < outTiles; ++d)
      dst[d * 16] = out[d][e] * inverse;
  }
#endif
}

bool wmmaDevice() {
  static int cached = -1;
  if (cached < 0) {
    int device = 0;
    hipDeviceProp_t properties{};
    cached = hipGetDevice(&device) == hipSuccess &&
             hipGetDeviceProperties(&properties, device) == hipSuccess &&
             properties.warpSize == kWarp &&
             std::strncmp(properties.gcnArchName, "gfx11", 5) == 0;
  }
  return cached == 1;
}

template <int D, int KeyTile, int RowWaves>
int launch(const TileAttentionArgs &a) {
  constexpr int kBlockRows = RowWaves * kTileRows;
  constexpr int kThreads = 2 * RowWaves * kWarp;
  const int64_t ratio = a.queryHeads / a.kvHeads;
  const int64_t rows = a.queryTokens * ratio;
  const dim3 grid(static_cast<unsigned>((rows + kBlockRows - 1) / kBlockRows),
                  static_cast<unsigned>(a.kvHeads),
                  static_cast<unsigned>(a.batchCount));
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      (wmmaAttentionKernel<D, KeyTile, RowWaves>), grid, dim3(kThreads), 0,
      a.stream, a.query,
      a.keyCache, a.valueCache, a.mask, a.sinks, a.writtenRows, a.output,
      static_cast<int>(a.queryTokens), static_cast<int>(a.queryHeads),
      static_cast<int>(a.kvHeads), static_cast<int>(ratio),
      static_cast<int>(a.cacheCapacity),
      static_cast<int>(std::min<int64_t>(a.liveKeys, a.cacheCapacity)),
      static_cast<int>(a.writtenRowCount), static_cast<int>(a.valueWidth),
      static_cast<int>(std::max<int64_t>(a.maskBatchCount, 1)), a.scale);
  return static_cast<int>(hipGetLastError());
}

bool wmmaTakes(const TileAttentionArgs &a) {
  return a.mask && a.headDimension == a.valueDimension &&
         (a.headDimension == 64 || a.headDimension == 128 ||
          a.headDimension == 256) &&
         a.valueWidth % 8 == 0 &&
         a.queryTokens * (a.queryHeads / a.kvHeads) <= INT32_MAX &&
         a.cacheCapacity * a.kvHeads *
                 std::max(a.headDimension, a.valueWidth) <=
             INT32_MAX &&
         a.cacheCapacity * a.queryTokens <= INT32_MAX &&
         a.batchCount <= 65535 && a.kvHeads <= 65535 && wmmaDevice();
}

template <int D>
int launchWidth(const TileAttentionArgs &a, const WmmaConfig &config) {
  if (config.keyTile == 32 && config.rowWaves == 4)
    return launch<D, 32, 4>(a);
  if (config.keyTile == 32 && config.rowWaves == 2)
    return launch<D, 32, 2>(a);
  if (config.keyTile == 64 && config.rowWaves == 4)
    return launch<D, 64, 4>(a);
  if (config.keyTile == 64 && config.rowWaves == 2)
    return launch<D, 64, 2>(a);
  return kTileUnsupported;
}

} // namespace

bool wmmaAttentionTakes(const TileAttentionArgs &a, const WmmaConfig &config) {
  return wmmaTakes(a) &&
         (config.keyTile == 32 || config.keyTile == 64) &&
         (config.rowWaves == 2 || config.rowWaves == 4);
}

int launchWmmaAttention(const TileAttentionArgs &a, const WmmaConfig &config) {
  if (!wmmaAttentionTakes(a, config))
    return kTileUnsupported;
  switch (a.headDimension) {
  case 64:
    return launchWidth<64>(a, config);
  case 128:
    return launchWidth<128>(a, config);
  default:
    return launchWidth<256>(a, config);
  }
}

} // namespace token_major_gqa
