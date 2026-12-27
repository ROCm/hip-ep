/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip_token_major_gqa: its arguments checked, the call run on
// llama.cpp's tile kernel (token_major_gqa_tile.hip).

#include "hip_custom_kernels.h"

#include "token_major_gqa_tile.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

#if defined(HIP_EP_DEVICE_ONLY)
namespace {

constexpr int kTmGqaBlock = 128;
constexpr int kTmGqaWarp = 32;
constexpr int kTmGqaWarps = kTmGqaBlock / kTmGqaWarp;

template <int D, bool HasWrittenRows>
static __device__ __forceinline__ void tokenMajorGqaDevice(
    const float *__restrict__ query, const __half *__restrict__ keyCache,
    const __half *__restrict__ valueCache, const __half *__restrict__ mask,
    const int64_t *__restrict__ writtenRows, float *__restrict__ output,
    int64_t queryTokens, int64_t queryHeads, int64_t kvHeads,
    int64_t cacheCapacity, int64_t writtenRowCount, int64_t maskBatchCount,
    float scale) {
  // Grid: (queryHeads, queryTokens, batchCount)
  const int64_t h = blockIdx.x;
  const int64_t s = blockIdx.y;
  const int64_t b = blockIdx.z;
  const int tid = threadIdx.x;
  const int lane = tid % kTmGqaWarp;
  const int warp = tid / kTmGqaWarp;

  int64_t liveKeys = cacheCapacity;
  if constexpr (HasWrittenRows) {
    int64_t maxWritten = -1;
    for (int64_t i = 0; i < writtenRowCount; ++i) {
      const int64_t w = writtenRows[i];
      if (w > maxWritten)
        maxWritten = w;
    }
    liveKeys = maxWritten + 1;
    if (liveKeys < 0)
      liveKeys = 0;
    if (liveKeys > cacheCapacity)
      liveKeys = cacheCapacity;
  }

  constexpr int kPerLane = (D + kTmGqaWarp - 1) / kTmGqaWarp;
  const int64_t kvHead = h / (queryHeads / kvHeads);
  const float *qRow = query + ((b * queryTokens + s) * queryHeads + h) * D;
  float qReg[kPerLane];
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int d = lane + i * kTmGqaWarp;
    qReg[i] = d < D ? qRow[d] * scale : 0.0f;
  }

  const __half *maskRow =
      mask + ((b % maskBatchCount) * queryTokens + s) * cacheCapacity;
  const __half *kBase = keyCache + b * cacheCapacity * kvHeads * D + kvHead * D;
  const __half *vBase =
      valueCache + b * cacheCapacity * kvHeads * D + kvHead * D;

  float mMax = -3.402823466e+38f;
  float lSum = 0.0f;
  float acc[kPerLane];
#pragma unroll
  for (int i = 0; i < kPerLane; ++i)
    acc[i] = 0.0f;

  for (int64_t k = warp; k < liveKeys; k += kTmGqaWarps) {
    const float mBias = __half2float(maskRow[k]);
    if (isinf(mBias) && mBias < 0.0f)
      continue;
    const __half *kPtr = kBase + k * kvHeads * D;
    float dot = 0.0f;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const int d = lane + i * kTmGqaWarp;
      if (d < D)
        dot += qReg[i] * __half2float(kPtr[d]);
    }
#pragma unroll
    for (int off = kTmGqaWarp / 2; off > 0; off >>= 1)
      dot += __shfl_xor(dot, off, kTmGqaWarp);
    const float score = dot + mBias;
    const float newMax = fmaxf(mMax, score);
    const float alpha = mMax > -3.0e+38f ? expf(mMax - newMax) : 0.0f;
    const float p = expf(score - newMax);
    lSum = lSum * alpha + p;
    mMax = newMax;
    const __half *vPtr = vBase + k * kvHeads * D;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const int d = lane + i * kTmGqaWarp;
      if (d < D)
        acc[i] = acc[i] * alpha + p * __half2float(vPtr[d]);
    }
  }

  __shared__ float smMax[kTmGqaWarps];
  __shared__ float smSum[kTmGqaWarps];
  __shared__ float smAcc[kTmGqaWarps][D];
  if (lane == 0) {
    smMax[warp] = mMax;
    smSum[warp] = lSum;
  }
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int d = lane + i * kTmGqaWarp;
    if (d < D)
      smAcc[warp][d] = acc[i];
  }
  __syncthreads();

  if (warp == 0) {
    float gMax = -3.402823466e+38f;
#pragma unroll
    for (int w = 0; w < kTmGqaWarps; ++w)
      if (smSum[w] > 0.0f)
        gMax = fmaxf(gMax, smMax[w]);

    float gSum = 0.0f;
    float wScale[kTmGqaWarps];
#pragma unroll
    for (int w = 0; w < kTmGqaWarps; ++w) {
      wScale[w] = smSum[w] > 0.0f ? expf(smMax[w] - gMax) : 0.0f;
      gSum += smSum[w] * wScale[w];
    }
    const float inv = gSum > 0.0f ? 1.0f / gSum : 0.0f;
    float *outRow = output + ((b * queryTokens + s) * queryHeads + h) * D;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const int d = lane + i * kTmGqaWarp;
      if (d < D) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kTmGqaWarps; ++w)
          sum += smAcc[w][d] * wScale[w];
        outRow[d] = sum * inv;
      }
    }
  }
}

} // namespace

#define HIPEP_DEFINE_TOKEN_MAJOR_GQA_NATIVE(D_VAL)                             \
  extern "C" __global__ __launch_bounds__(kTmGqaBlock) void                    \
      hipep_native_token_major_gqa_d##D_VAL(                                   \
          const float *__restrict__ query, const void *__restrict__ keyCache,  \
          const void *__restrict__ valueCache, const void *__restrict__ mask,  \
          float *__restrict__ output, int64_t queryTokens, int64_t queryHeads, \
          int64_t kvHeads, int64_t cacheCapacity, int64_t maskBatchCount,      \
          float scale) {                                                       \
    tokenMajorGqaDevice<D_VAL, false>(                                         \
        query, static_cast<const __half *>(keyCache),                          \
        static_cast<const __half *>(valueCache),                               \
        static_cast<const __half *>(mask), nullptr, output, queryTokens,       \
        queryHeads, kvHeads, cacheCapacity, 0, maskBatchCount, scale);         \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kTmGqaBlock) void                    \
      hipep_native_token_major_gqa_rows_d##D_VAL(                              \
          const float *__restrict__ query, const void *__restrict__ keyCache,  \
          const void *__restrict__ valueCache, const void *__restrict__ mask,  \
          const int64_t *__restrict__ writtenRows, float *__restrict__ output, \
          int64_t queryTokens, int64_t queryHeads, int64_t kvHeads,            \
          int64_t cacheCapacity, int64_t writtenRowCount,                      \
          int64_t maskBatchCount, float scale) {                               \
    tokenMajorGqaDevice<D_VAL, true>(                                          \
        query, static_cast<const __half *>(keyCache),                          \
        static_cast<const __half *>(valueCache),                               \
        static_cast<const __half *>(mask), writtenRows, output, queryTokens,   \
        queryHeads, kvHeads, cacheCapacity, writtenRowCount, maskBatchCount,   \
        scale);                                                                \
  }

HIPEP_DEFINE_TOKEN_MAJOR_GQA_NATIVE(64)
HIPEP_DEFINE_TOKEN_MAJOR_GQA_NATIVE(80)
HIPEP_DEFINE_TOKEN_MAJOR_GQA_NATIVE(96)
HIPEP_DEFINE_TOKEN_MAJOR_GQA_NATIVE(112)
HIPEP_DEFINE_TOKEN_MAJOR_GQA_NATIVE(128)
HIPEP_DEFINE_TOKEN_MAJOR_GQA_NATIVE(256)
#undef HIPEP_DEFINE_TOKEN_MAJOR_GQA_NATIVE
#endif

#if !defined(HIP_EP_DEVICE_ONLY)
namespace {

token_major_gqa::TileAttentionArgs
tileArguments(int64_t batchCount, int64_t queryTokens, int64_t queryHeads,
              int64_t kvHeads, int64_t cacheCapacity, int64_t headDimension,
              int64_t valueDimension, int64_t valueWidth,
              int64_t maskBatchCount) {
  token_major_gqa::TileAttentionArgs args{};
  args.batchCount = batchCount;
  args.queryTokens = queryTokens;
  args.queryHeads = queryHeads;
  args.kvHeads = kvHeads;
  args.cacheCapacity = cacheCapacity;
  args.liveKeys = cacheCapacity;
  args.headDimension = headDimension;
  args.valueDimension = valueDimension;
  args.valueWidth = valueWidth;
  args.maskBatchCount = maskBatchCount;
  return args;
}

} // namespace

extern "C" size_t hip_token_major_gqa_scratch_size(
    int64_t batchCount, int64_t queryTokens, int64_t queryHeads,
    int64_t kvHeads, int64_t cacheCapacity, int64_t headDimension,
    int64_t valueDimension) {
  if (batchCount <= 0 || queryTokens <= 0 || queryHeads <= 0 || kvHeads <= 0 ||
      cacheCapacity <= 0 || queryHeads % kvHeads != 0 ||
      !hip_token_major_gqa_dimensions_valid(headDimension, valueDimension))
    return 0;
  // (The value cache's row width moves no scratch.)
  token_major_gqa::TileAttentionArgs args = tileArguments(
      batchCount, queryTokens, queryHeads, kvHeads, cacheCapacity,
      headDimension, valueDimension, headDimension, /*maskBatchCount=*/1);
  // Only the shape matters for the plan; a non-null pointer stands for the
  // mask.
  args.mask = reinterpret_cast<const __half *>(&args);
  return token_major_gqa::tileAttentionScratchBytes(args);
}

extern "C" int hip_token_major_gqa(
    void *stream, const float *query, const void *keyCache,
    const void *valueCache, const void *mask, float *output,
    int64_t batchCount, int64_t queryTokens, int64_t queryHeads,
    int64_t kvHeads, int64_t cacheCapacity, const int64_t *writtenRows,
    int64_t writtenRowCount, int64_t headDimension, int64_t valueDimension,
    int64_t valueWidth, int64_t maskBatchCount, float scale, const float *sinks,
    void *scratch, size_t scratchSize) {
  if (!query || !keyCache || !valueCache || !mask || !output) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_token_major_gqa: null tensor\n");
    return -1;
  }
  if (batchCount <= 0 || queryTokens <= 0 || queryHeads <= 0 || kvHeads <= 0 ||
      cacheCapacity <= 0 || writtenRowCount < 0 ||
      (writtenRows == nullptr) != (writtenRowCount == 0) ||
      !hip_token_major_gqa_dimensions_valid(headDimension, valueDimension) ||
      valueWidth < valueDimension || queryHeads % kvHeads != 0 ||
      (maskBatchCount != 1 && maskBatchCount != batchCount) ||
      !std::isfinite(scale) || scale <= 0.0f) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_token_major_gqa: invalid shape or "
                 "scale\n");
    return -1;
  }
  token_major_gqa::TileAttentionArgs args = tileArguments(
      batchCount, queryTokens, queryHeads, kvHeads, cacheCapacity,
      headDimension, valueDimension, valueWidth, maskBatchCount);
  args.stream = static_cast<hipStream_t>(stream);
  args.query = query;
  args.keyCache = static_cast<const __half *>(keyCache);
  args.valueCache = static_cast<const __half *>(valueCache);
  args.mask = static_cast<const __half *>(mask);
  args.output = output;
  args.writtenRows = writtenRows;
  args.writtenRowCount = writtenRowCount;
  args.scale = scale;
  args.sinks = sinks;
  args.scratch = scratch;
  args.scratchBytes = scratchSize;
  const int status = token_major_gqa::launchTileAttention(args);
  if (status == token_major_gqa::kTileUnsupported) {
    std::fprintf(stderr, "[custom_kernels] hip_token_major_gqa: no tile "
                         "kernel takes this call\n");
    return -1;
  }
  return status;
}
#endif
