/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip_token_major_gqa for a decode step on RDNA (wave32): few query rows a
// KV head, whose attention reads each key and value once and is bound by how
// fast the cache streams from memory, not by its arithmetic.
//
// Block (s, b, c) takes key stages s, s + S, ... (KT keys each) of sequence b
// for KV-head group c (GB KV heads, adjacent in the token-major cache, so a
// stage is KT contiguous runs of GB * D halves). A stage's keys and values are
// read into registers one stage ahead and stored to LDS. Wave w takes KV head
// w / WPG of the group and dims [(w % WPG) * D / WPG, ...) of it: lane (r, p)
// holds query row r's (token r / R, head r % R) slice of those dims as halves,
// its partial dot with each key is summed over the row's P lanes and, when a
// head spans several waves, over them through LDS. The row's online softmax
// and its p * V for the lane's dims then follow, so the block leaves one
// partial result a query row, merged by the tile kernel's merge
// (launchSplitCombine). Stages whose mask hides every key from every query
// row are neither read nor scored (a sliding window's ring of cache rows),
// nor are the rows past the cache update's last written row.

#include "hip_arch_compat.h"
#include "token_major_gqa_tile.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace token_major_gqa {
namespace {

#if defined(__HIP_DEVICE_COMPILE__) && HIPDNN_WAVE_SIZE == 32 &&               \
    (defined(__GFX11__) || defined(__GFX12__))
#define HIP_TOKEN_MAJOR_GQA_DECODE 1
#endif

constexpr int kLanes = 32;
constexpr int kWaves = 8;
constexpr int kThreads = kWaves * kLanes;
// A stage's keys and values: 16 KB each.
constexpr int kStageHalves = 8192;
constexpr int kMaxStageKeys = 32;
// The most query rows a KV head, and the most dims a lane, a block holds.
constexpr int kMaxRows = 16;
constexpr int kMaxLaneDims = 64;
// Stages a block may skip by the mask: words of its visibility bitmap.
constexpr int kVisibleWords = 64;
constexpr float kLog2e = 1.4426950408889634f;

typedef _Float16 Half2 __attribute__((ext_vector_type(2)));

/// The instantiation's shape: head width D, KV heads a block GB, query rows
/// a KV head padded to a power of two RP.
template <int D, int GB, int RP> struct DecodeShape {
  static constexpr int kWavesPerHead = kWaves / GB;
  static constexpr int kLanesPerRow = kLanes / RP;
  static constexpr int kWaveDims = D / kWavesPerHead;
  static constexpr int kLaneDims = kWaveDims / kLanesPerRow;
  static constexpr int kStageKeys =
      std::min(kMaxStageKeys, kStageHalves / (GB * D));
  static constexpr int kRowUnits = GB * D / 8; // uint4 a key's row
  static constexpr int kStageUnits = kStageKeys * kRowUnits;
  static constexpr int kLoads = kStageUnits / kThreads;
  static constexpr bool kValid =
      kWaves % GB == 0 && D % kWavesPerHead == 0 &&
      kWaveDims % kLanesPerRow == 0 && kLaneDims % 8 == 0 &&
      kLaneDims <= kMaxLaneDims && kStageUnits % kThreads == 0 &&
      kLoads >= 1;
};

template <int D, int GB, int RP>
__global__ void __launch_bounds__(kThreads)
    decodeAttentionKernel(const float *__restrict__ query,
                          const __half *__restrict__ keys,
                          const __half *__restrict__ values,
                          const __half *__restrict__ mask,
                          const int64_t *__restrict__ writtenRows,
                          float *__restrict__ partial,
                          float2 *__restrict__ partialMeta, int queryTokens,
                          int queryHeads, int kvHeads, int ratio,
                          int capacity, int liveKeys, int writtenRowCount,
                          int maskBatches, float scale) {
#if defined(HIP_TOKEN_MAJOR_GQA_DECODE)
  using Shape = DecodeShape<D, GB, RP>;
  constexpr int WPG = Shape::kWavesPerHead, P = Shape::kLanesPerRow;
  constexpr int WD = Shape::kWaveDims, SL = Shape::kLaneDims;
  constexpr int KT = Shape::kStageKeys, LOADS = Shape::kLoads;
  constexpr int ROW_UNITS = Shape::kRowUnits;
  static_assert(Shape::kValid, "decode shape");
  __shared__ __align__(16) _Float16 keyStage[KT * GB * D];
  __shared__ __align__(16) _Float16 valueStage[KT * GB * D];
  __shared__ float scoreParts[WPG > 1 ? kWaves * KT * RP : 1];
  // The stage's mask entries: [token][key], as F32 in base 2.
  __shared__ float maskStage[kMaxRows * KT];
  __shared__ uint32_t visible[kVisibleWords];

  const int thread = threadIdx.x, lane = thread % kLanes,
            wave = thread / kLanes;
  const int head = wave / WPG, part = wave % WPG;
  const int row = lane / P, slice = lane % P;
  const int rows = queryTokens * ratio;
  const bool real = row < rows;
  const int token = real ? row / ratio : 0;
  const int kvHead = blockIdx.z * GB + head;
  const int64_t sequence = blockIdx.y;
  const int split = blockIdx.x, splits = gridDim.x;
  const int dim0 = part * WD + slice * SL;

  // The keys read: the live ones up to one past the cache update's highest
  // written row. Every thread reads the few written rows of a step itself.
  int keyEnd = min(liveKeys, capacity);
  if (writtenRows) {
    int highest = 0;
    for (int i = 0; i < writtenRowCount; ++i)
      highest = max(highest, static_cast<int>(writtenRows[i]) + 1);
    keyEnd = min(keyEnd, highest);
  }
  // This block's stages: stage i is keys [(split + i * splits) * KT, + KT).
  const int stages = keyEnd > split * KT
                         ? (keyEnd - split * KT + splits * KT - 1) /
                               (splits * KT)
                         : 0;
  const __half *maskBase =
      mask + (sequence % maskBatches) * static_cast<int64_t>(queryTokens) *
                 capacity;

  // The row's query slice, scaled into base 2. Its loads are all issued
  // before any is used: one round trip, not one a value.
  Half2 q[SL / 2];
  {
    const float4 *qp = reinterpret_cast<const float4 *>(
        query +
        ((sequence * queryTokens + token) * queryHeads + kvHead * ratio +
         (real ? row % ratio : 0)) *
            D +
        dim0);
    float4 x[SL / 4];
#pragma unroll
    for (int i = 0; i < SL / 4; ++i)
      x[i] = qp[i];
    const float s = real ? scale * kLog2e : 0.f;
#pragma unroll
    for (int i = 0; i < SL / 4; ++i) {
      q[2 * i][0] = static_cast<_Float16>(x[i].x * s);
      q[2 * i][1] = static_cast<_Float16>(x[i].y * s);
      q[2 * i + 1][0] = static_cast<_Float16>(x[i].z * s);
      q[2 * i + 1][1] = static_cast<_Float16>(x[i].w * s);
    }
  }
  float out[SL];
#pragma unroll
  for (int i = 0; i < SL; ++i)
    out[i] = 0.f;
  float rowMax = -INFINITY, rowSum = 0.f;

  const int64_t keyRowStride = static_cast<int64_t>(kvHeads) * D;
  const __half *keyBase =
      keys + sequence * capacity * keyRowStride +
      static_cast<int64_t>(blockIdx.z) * GB * D;
  const __half *valueBase =
      values + sequence * capacity * keyRowStride +
      static_cast<int64_t>(blockIdx.z) * GB * D;
  uint4 keyChunks[LOADS], valueChunks[LOADS];
  // Thread i < queryTokens * KT also carries mask entry (i / KT, i % KT).
  __half maskEntry = __float2half(0.f);
  const auto load = [&](int key0) {
#pragma unroll
    for (int i = 0; i < LOADS; ++i) {
      const int unit = thread + i * kThreads;
      const int key = key0 + unit / ROW_UNITS;
      const int64_t offset = key * keyRowStride + (unit % ROW_UNITS) * 8;
      if (key < keyEnd) {
        keyChunks[i] = *reinterpret_cast<const uint4 *>(keyBase + offset);
        valueChunks[i] = *reinterpret_cast<const uint4 *>(valueBase + offset);
      } else {
        keyChunks[i] = make_uint4(0, 0, 0, 0);
        valueChunks[i] = make_uint4(0, 0, 0, 0);
      }
    }
    if (thread < queryTokens * KT) {
      const int key = key0 + thread % KT;
      maskEntry = key < keyEnd ? maskBase[static_cast<int64_t>(thread / KT) *
                                              capacity +
                                          key]
                               : __float2half(-INFINITY);
    }
  };

  // Which of this block's stages any query row sees.
  for (int i = thread; i < kVisibleWords; i += kThreads)
    visible[i] = 0;
  __syncthreads();
  // A few entries a thread per round trip.
  constexpr int kScanBatch = 4;
  const int entries = min(stages, kVisibleWords * 32) * KT * queryTokens;
  for (int first = thread; first < entries; first += kScanBatch * kThreads) {
    // Every load is issued (an entry past the end reads key 0) before any
    // is used.
    uint32_t bits[kScanBatch];
    bool counted[kScanBatch];
#pragma unroll
    for (int j = 0; j < kScanBatch; ++j) {
      const int entry = first + j * kThreads;
      const int i = entry / (KT * queryTokens);
      const int k = entry / queryTokens % KT, t = entry % queryTokens;
      const int key = (split + i * splits) * KT + k;
      counted[j] = entry < entries && key < keyEnd;
      bits[j] = reinterpret_cast<const uint16_t *>(
          maskBase)[static_cast<int64_t>(counted[j] ? t : 0) * capacity +
                    (counted[j] ? key : 0)];
    }
#pragma unroll
    for (int j = 0; j < kScanBatch; ++j) {
      const int i = (first + j * kThreads) / (KT * queryTokens);
      if (counted[j] && (bits[j] & 0x7c00) != 0x7c00)
        atomicOr(&visible[i / 32], 1u << (i % 32));
    }
  }
  __syncthreads();
  // Past the bitmap, every stage is read.
  const auto stageSeen = [&](int i) {
    return i >= kVisibleWords * 32 || (visible[i / 32] >> (i % 32)) & 1u;
  };
  const auto nextSeen = [&](int i) {
    while (i < stages && !stageSeen(i))
      ++i;
    return i;
  };

  int stage = nextSeen(0);
  if (stage < stages)
    load((split + stage * splits) * KT);
  while (stage < stages) {
    const int key0 = (split + stage * splits) * KT;
#pragma unroll
    for (int i = 0; i < LOADS; ++i) {
      reinterpret_cast<uint4 *>(keyStage)[thread + i * kThreads] = keyChunks[i];
      reinterpret_cast<uint4 *>(valueStage)[thread + i * kThreads] =
          valueChunks[i];
    }
    if (thread < queryTokens * KT)
      maskStage[thread] = __half2float(maskEntry) * kLog2e;
    __syncthreads();
    const int next = nextSeen(stage + 1);
    if (next < stages)
      load((split + next * splits) * KT);

    float score[KT];
#pragma unroll
    for (int k = 0; k < KT; ++k) {
      const uint4 *kp = reinterpret_cast<const uint4 *>(
          keyStage + (k * GB + head) * D + dim0);
      float a = 0.f;
#pragma unroll
      for (int c = 0; c < SL / 8; ++c) {
        const uint4 w = kp[c];
        a = __builtin_amdgcn_fdot2(__builtin_bit_cast(Half2, w.x), q[4 * c],
                                   a, false);
        a = __builtin_amdgcn_fdot2(__builtin_bit_cast(Half2, w.y),
                                   q[4 * c + 1], a, false);
        a = __builtin_amdgcn_fdot2(__builtin_bit_cast(Half2, w.z),
                                   q[4 * c + 2], a, false);
        a = __builtin_amdgcn_fdot2(__builtin_bit_cast(Half2, w.w),
                                   q[4 * c + 3], a, false);
      }
#pragma unroll
      for (int o = 1; o < P; o <<= 1)
        a += __shfl_xor(a, o);
      score[k] = a;
    }
    if constexpr (WPG > 1) {
      // A head's waves each scored their dims: the sum over them.
      if (slice == 0)
#pragma unroll
        for (int k = 0; k < KT; ++k)
          scoreParts[(wave * KT + k) * RP + row] = score[k];
      __syncthreads();
#pragma unroll
      for (int k = 0; k < KT; ++k) {
        float a = 0.f;
#pragma unroll
        for (int o = 0; o < WPG; ++o)
          a += scoreParts[((head * WPG + o) * KT + k) * RP + row];
        score[k] = a;
      }
    }
    float tileMax = -INFINITY;
#pragma unroll
    for (int k = 0; k < KT; ++k) {
      const float m = maskStage[token * KT + k];
      score[k] = m == -INFINITY ? -INFINITY : score[k] + m;
      tileMax = fmaxf(tileMax, score[k]);
    }
    const float newMax = fmaxf(rowMax, tileMax);
    const float base = newMax == -INFINITY ? 0.f : newMax;
    const float rescale = __builtin_amdgcn_exp2f(rowMax - base);
#pragma unroll
    for (int i = 0; i < SL; ++i)
      out[i] *= rescale;
    float tileSum = 0.f;
#pragma unroll
    for (int k = 0; k < KT; ++k) {
      const float p = __builtin_amdgcn_exp2f(score[k] - base);
      tileSum += p;
      const uint4 *vp = reinterpret_cast<const uint4 *>(
          valueStage + (k * GB + head) * D + dim0);
#pragma unroll
      for (int c = 0; c < SL / 8; ++c) {
        const uint4 w = vp[c];
        const Half2 *h = reinterpret_cast<const Half2 *>(&w);
#pragma unroll
        for (int x = 0; x < 4; ++x) {
          out[8 * c + 2 * x] =
              fmaf(p, static_cast<float>(h[x][0]), out[8 * c + 2 * x]);
          out[8 * c + 2 * x + 1] =
              fmaf(p, static_cast<float>(h[x][1]), out[8 * c + 2 * x + 1]);
        }
      }
    }
    rowSum = rowSum * rescale + tileSum;
    rowMax = newMax;
    stage = next;
    __syncthreads();
  }

  if (!real)
    return;
  // The partial result of output row ((b T + t) H + query head), as the tile
  // kernel's parallel blocks leave theirs; no visible key: zeros, (-inf, 0).
  const int64_t outputRow =
      (sequence * queryTokens + token) * queryHeads + kvHead * ratio +
      row % ratio;
  float *dst = partial + (outputRow * splits + split) * D + dim0;
#pragma unroll
  for (int i = 0; i < SL; ++i)
    dst[i] = out[i];
  if (slice == 0 && part == 0)
    partialMeta[outputRow * splits + split] =
        make_float2(rowMax / kLog2e, rowSum);
#endif
}

bool decodeDevice() {
  static int cached = -1;
  if (cached < 0) {
    int device = 0;
    hipDeviceProp_t properties{};
    cached = hipGetDevice(&device) == hipSuccess &&
             hipGetDeviceProperties(&properties, device) == hipSuccess &&
             properties.warpSize == kLanes &&
             (std::strncmp(properties.gcnArchName, "gfx11", 5) == 0 ||
              std::strncmp(properties.gcnArchName, "gfx12", 5) == 0);
  }
  return cached == 1;
}

int multiprocessors() {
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

int paddedRows(int64_t rows) {
  int padded = 1;
  while (padded < rows)
    padded *= 2;
  return padded;
}

// The KV heads a block takes: the most, of 8, 4, 2 and 1, that divide them.
int blockKvHeads(int64_t kvHeads) {
  for (int heads : {8, 4, 2})
    if (kvHeads % heads == 0)
      return heads;
  return 1;
}

/// Calls `visit` with the instantiation (D, GB, RP) of the call's shape, or
/// returns kTileUnsupported.
template <typename Visitor>
int visitDecode(const TileAttentionArgs &a, Visitor &&visit) {
  const int rp = paddedRows(a.queryTokens * (a.queryHeads / a.kvHeads));
  const int gb = blockKvHeads(a.kvHeads);
  int status = kTileUnsupported;
  const auto tryShape = [&](auto d, auto g, auto r) {
    constexpr int D = decltype(d)::value, GB = decltype(g)::value,
                  RP = decltype(r)::value;
    if constexpr (DecodeShape<D, GB, RP>::kValid)
      if (status == kTileUnsupported && a.headDimension == D && gb == GB &&
          rp == RP)
        status = visit(d, g, r);
  };
  const auto forRows = [&](auto d, auto g) {
    tryShape(d, g, std::integral_constant<int, 1>{});
    tryShape(d, g, std::integral_constant<int, 2>{});
    tryShape(d, g, std::integral_constant<int, 4>{});
    tryShape(d, g, std::integral_constant<int, 8>{});
    tryShape(d, g, std::integral_constant<int, 16>{});
  };
  const auto forGroups = [&](auto d) {
    forRows(d, std::integral_constant<int, 1>{});
    forRows(d, std::integral_constant<int, 2>{});
    forRows(d, std::integral_constant<int, 4>{});
    forRows(d, std::integral_constant<int, 8>{});
  };
  forGroups(std::integral_constant<int, 64>{});
  forGroups(std::integral_constant<int, 128>{});
  forGroups(std::integral_constant<int, 256>{});
  forGroups(std::integral_constant<int, 512>{});
  return status;
}

/// Key splits a call's blocks take: a wave of blocks a sequence, each with at
/// least two stages of the capacity. A function of the static shape.
int decodeSplits(const TileAttentionArgs &a, int stageKeys) {
  const int64_t stages = (a.cacheCapacity + stageKeys - 1) / stageKeys;
  const int64_t groups = a.kvHeads / blockKvHeads(a.kvHeads) * a.batchCount;
  const int64_t wanted =
      std::max<int64_t>(1, multiprocessors() / std::max<int64_t>(groups, 1));
  return static_cast<int>(std::max<int64_t>(
      1, std::min({wanted, stages / 2, int64_t{kMaxCombinedSplits}})));
}

int stageKeysOf(const TileAttentionArgs &a) {
  int keys = 0;
  visitDecode(a, [&](auto d, auto g, auto r) {
    keys = DecodeShape<decltype(d)::value, decltype(g)::value,
                       decltype(r)::value>::kStageKeys;
    return 0;
  });
  return keys;
}

} // namespace

bool decodeAttentionTakes(const TileAttentionArgs &a) {
  const int64_t rows = a.queryTokens * (a.queryHeads / a.kvHeads);
  // The query, keys and values are read 16 bytes at a time.
  const auto aligned = [](const void *p) {
    return reinterpret_cast<uintptr_t>(p) % 16 == 0;
  };
  return a.mask && a.maxVisible == 0 && aligned(a.query) &&
         aligned(a.keyCache) && aligned(a.valueCache) &&
         a.headDimension == a.valueDimension &&
         a.valueWidth == a.headDimension && rows <= kMaxRows &&
         a.cacheCapacity * a.kvHeads * a.headDimension <= INT32_MAX &&
         a.cacheCapacity * a.queryTokens <= INT32_MAX &&
         a.batchCount <= 65535 && decodeDevice() && stageKeysOf(a) > 0 &&
         a.queryTokens * stageKeysOf(a) <= kThreads;
}

size_t decodeAttentionScratchBytes(const TileAttentionArgs &a) {
  if (!decodeAttentionTakes(a))
    return 0;
  const int splits = decodeSplits(a, stageKeysOf(a));
  const int64_t rows = a.batchCount * a.queryTokens * a.queryHeads;
  return static_cast<size_t>(rows) * splits *
         (a.valueDimension * sizeof(float) + sizeof(float2));
}

int launchDecodeAttention(const TileAttentionArgs &a) {
  if (!decodeAttentionTakes(a))
    return kTileUnsupported;
  const int stageKeys = stageKeysOf(a);
  const int splits = decodeSplits(a, stageKeys);
  if (!a.scratch || a.scratchBytes < decodeAttentionScratchBytes(a))
    return kTileUnsupported;
  auto *parts = static_cast<float *>(a.scratch);
  auto *meta = reinterpret_cast<float2 *>(
      parts + a.batchCount * a.queryTokens * a.queryHeads * splits *
                  a.valueDimension);
  const int status = visitDecode(a, [&](auto d, auto g, auto r) {
    constexpr int D = decltype(d)::value, GB = decltype(g)::value,
                  RP = decltype(r)::value;
    (void)hipGetLastError();
    hipLaunchKernelGGL(
        (decodeAttentionKernel<D, GB, RP>),
        dim3(static_cast<unsigned>(splits),
             static_cast<unsigned>(a.batchCount),
             static_cast<unsigned>(a.kvHeads / GB)),
        dim3(kThreads), 0, a.stream, a.query, a.keyCache, a.valueCache,
        a.mask, a.writtenRows, parts, meta, static_cast<int>(a.queryTokens),
        static_cast<int>(a.queryHeads), static_cast<int>(a.kvHeads),
        static_cast<int>(a.queryHeads / a.kvHeads),
        static_cast<int>(a.cacheCapacity),
        static_cast<int>(std::min<int64_t>(a.liveKeys, a.cacheCapacity)),
        static_cast<int>(a.writtenRowCount),
        static_cast<int>(std::max<int64_t>(a.maskBatchCount, 1)), a.scale);
    return static_cast<int>(hipGetLastError());
  });
  if (status != 0)
    return status;
  return launchSplitCombine(a, parts, meta, splits, stageKeys);
}

} // namespace token_major_gqa
