/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// hip_token_major_gqa: its arguments checked, the call run on the kernel
// its plan names (token_major_gqa_plan.hip): the matrix-core kernel
// (token_major_gqa_wmma.hip), or for a plan of llama.cpp's tile kernel
// (token_major_gqa_tile.hip) the streaming decode kernel
// (token_major_gqa_decode.hip) where it takes the call;
// hip_token_major_gqa_configured runs it on the kernel a caller names
// instead.

#include "hip/kquant_abi.h"
#include "hip_custom_kernels.h"
#include "hip/token_major_gqa_abi.h"

#include "token_major_gqa_tile.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

#if defined(HIP_EP_DEVICE_ONLY)
namespace {

constexpr int kTmGqaBlock = 128;
constexpr int kTmGqaWarp = 32;
constexpr int kTmGqaWarps = kTmGqaBlock / kTmGqaWarp;

__device__ __forceinline__ uint16_t tmGqaHalfBits(float value) {
  __half_raw raw = __half(value);
  return raw.x;
}

template <int D, bool HasWrittenRows, bool Q8Out = false>
static __device__ __forceinline__ void tokenMajorGqaDevice(
    const float *__restrict__ query, const __half *__restrict__ keyCache,
    const __half *__restrict__ valueCache, const __half *__restrict__ mask,
    const int64_t *__restrict__ writtenRows, void *__restrict__ output,
    int64_t queryTokens, int64_t queryHeads, int64_t kvHeads,
    int64_t cacheCapacity, int64_t writtenRowCount, int64_t maskBatchCount,
    float scale, int32_t sumMode = 0) {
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

  __shared__ int32_t smBoundMin[kTmGqaWarps];
  __shared__ int32_t smBoundMax[kTmGqaWarps];
  int32_t localMin = static_cast<int32_t>(liveKeys);
  int32_t localMax = -1;
  for (int32_t k = tid; k < static_cast<int32_t>(liveKeys); k += kTmGqaBlock) {
    const float mb = __half2float(maskRow[k]);
    if (!(isinf(mb) && mb < 0.0f)) {
      if (k < localMin)
        localMin = k;
      localMax = k;
    }
  }
#pragma unroll
  for (int off = kTmGqaWarp / 2; off > 0; off >>= 1) {
    const int32_t oMin = __shfl_xor(localMin, off, kTmGqaWarp);
    const int32_t oMax = __shfl_xor(localMax, off, kTmGqaWarp);
    if (oMin < localMin)
      localMin = oMin;
    if (oMax > localMax)
      localMax = oMax;
  }
  if (lane == 0) {
    smBoundMin[warp] = localMin;
    smBoundMax[warp] = localMax;
  }
  __syncthreads();
  int32_t rowMinKey = smBoundMin[0];
  int32_t rowMaxKey = smBoundMax[0];
#pragma unroll
  for (int w = 1; w < kTmGqaWarps; ++w) {
    if (smBoundMin[w] < rowMinKey)
      rowMinKey = smBoundMin[w];
    if (smBoundMax[w] > rowMaxKey)
      rowMaxKey = smBoundMax[w];
  }

  for (int64_t k = static_cast<int64_t>(rowMinKey) + warp;
       k <= static_cast<int64_t>(rowMaxKey); k += kTmGqaWarps) {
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
    const int64_t headIdx = (b * queryTokens + s) * queryHeads + h;
    if constexpr (Q8Out) {
      static_assert(D % kTmGqaWarp == 0,
                    "Q8_1 GQA epilogue requires D divisible by 32");
      auto *q8Row =
          static_cast<hip_q8_1_block_t *>(output) + headIdx * (D / kTmGqaWarp);
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        const int d = lane + i * kTmGqaWarp;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kTmGqaWarps; ++w)
          sum += smAcc[w][d] * wScale[w];
        const float val = sum * inv;
        float maxVal = fabsf(val);
#pragma unroll
        for (int off = kTmGqaWarp / 2; off > 0; off >>= 1)
          maxVal = fmaxf(maxVal, __shfl_xor(maxVal, off, kTmGqaWarp));
        const float qScale = maxVal / 127.0f;
        int quant =
            qScale == 0.0f ? 0 : static_cast<int>(roundf(val / qScale));
        quant = quant < -127 ? -127 : (quant > 127 ? 127 : quant);
        int qSum = quant;
#pragma unroll
        for (int off = kTmGqaWarp / 2; off > 0; off >>= 1)
          qSum += __shfl_xor(qSum, off, kTmGqaWarp);
        hip_q8_1_block_t &blk = q8Row[i];
        blk.qs[lane] = static_cast<int8_t>(quant);
        if (lane == 0) {
          blk.d = tmGqaHalfBits(qScale);
          if (sumMode == 1) {
            const int16_t s16 = static_cast<int16_t>(qSum);
            __builtin_memcpy(&blk.s, &s16, sizeof(s16));
          } else {
            blk.s = tmGqaHalfBits(qScale * static_cast<float>(qSum));
          }
        }
      }
    } else {
      float *outRow = static_cast<float *>(output) + headIdx * D;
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
}

template <int HeadDim, bool HasRope>
__device__ __forceinline__ void qkNormRopeKvScatterDevice(
    const float *__restrict__ q, const float *__restrict__ k,
    const float *__restrict__ v, const float *__restrict__ qGamma,
    const float *__restrict__ kGamma, const float *__restrict__ cosCache,
    const float *__restrict__ sinCache, const int64_t *__restrict__ kIdxs,
    const int64_t *__restrict__ vIdxs, __half *__restrict__ keyCache,
    __half *__restrict__ valueCache, float *__restrict__ qOut,
    int32_t batchTokens, int32_t qHeads, int32_t kvHeads,
    int32_t cacheCapacity, int32_t rotaryDim, float qEps, float kEps) {
  static_assert(HeadDim % 32 == 0, "HeadDim must be a multiple of 32");
  constexpr int kPerLane = HeadDim / 32;
  const int32_t tok = static_cast<int32_t>(blockIdx.y);
  const int32_t task = static_cast<int32_t>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  if (tok >= batchTokens || task >= qHeads + 2 * kvHeads)
    return;

  if (task >= qHeads + kvHeads) {
    const int32_t vHead = task - (qHeads + kvHeads);
    int64_t slot = vIdxs[tok];
    if (slot < 0)
      slot += cacheCapacity;
    if (slot >= 0 && slot < cacheCapacity) {
      const float *vSrc =
          v + (static_cast<int64_t>(tok) * kvHeads + vHead) * HeadDim;
      __half *vDst =
          valueCache + (slot * kvHeads + vHead) * static_cast<int64_t>(HeadDim);
#pragma unroll
      for (int i = 0; i < kPerLane; ++i) {
        const int d = lane + i * 32;
        vDst[d] = __float2half(vSrc[d]);
      }
    }
    return;
  }

  const bool isQ = (task < qHeads);
  const int32_t head = isQ ? task : (task - qHeads);
  const int32_t numHeads = isQ ? qHeads : kvHeads;
  const float *src =
      (isQ ? q : k) + (static_cast<int64_t>(tok) * numHeads + head) * HeadDim;
  const float *gamma = isQ ? qGamma : kGamma;
  const float eps = isQ ? qEps : kEps;

  float vals[kPerLane];
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int d = lane + i * 32;
    const float x = src[d];
    vals[i] = x;
    ss += x * x;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    ss += __shfl_xor(ss, off, 32);
  const float invRms =
      rsqrtf(ss * (1.0f / static_cast<float>(HeadDim)) + eps);

  __shared__ float smem[HasRope ? HeadDim : 1];
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int d = lane + i * 32;
    const float n = vals[i] * invRms * gamma[d];
    if constexpr (HasRope)
      smem[d] = n;
    else
      vals[i] = n;
  }

  if constexpr (HasRope) {
    __syncthreads();
    const int halfRot = rotaryDim >> 1;
    const float *cosRow = cosCache + static_cast<int64_t>(tok) * halfRot;
    const float *sinRow = sinCache + static_cast<int64_t>(tok) * halfRot;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i) {
      const int d = lane + i * 32;
      float outV = smem[d];
      if (d < halfRot) {
        const float x0 = outV;
        const float x1 = smem[d + halfRot];
        const float c = cosRow[d];
        const float s = sinRow[d];
        outV = x0 * c - x1 * s;
      } else if (d < rotaryDim) {
        const int p = d - halfRot;
        const float x0 = smem[p];
        const float x1 = outV;
        const float c = cosRow[p];
        const float s = sinRow[p];
        outV = x0 * s + x1 * c;
      }
      vals[i] = outV;
    }
  }

  if (isQ) {
    float *qDst =
        qOut + (static_cast<int64_t>(tok) * qHeads + head) * HeadDim;
#pragma unroll
    for (int i = 0; i < kPerLane; ++i)
      qDst[lane + i * 32] = vals[i];
  } else {
    int64_t slot = kIdxs[tok];
    if (slot < 0)
      slot += cacheCapacity;
    if (slot >= 0 && slot < cacheCapacity) {
      __half *kDst =
          keyCache + (slot * kvHeads + head) * static_cast<int64_t>(HeadDim);
#pragma unroll
      for (int i = 0; i < kPerLane; ++i)
        kDst[lane + i * 32] = __float2half(vals[i]);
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
    tokenMajorGqaDevice<D_VAL, false, false>(                                  \
        query, static_cast<const __half *>(keyCache),                          \
        static_cast<const __half *>(valueCache),                               \
        static_cast<const __half *>(mask), nullptr, output, queryTokens,       \
        queryHeads, kvHeads, cacheCapacity, 0, maskBatchCount, scale, 0);      \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kTmGqaBlock) void                    \
      hipep_native_token_major_gqa_rows_d##D_VAL(                              \
          const float *__restrict__ query, const void *__restrict__ keyCache,  \
          const void *__restrict__ valueCache, const void *__restrict__ mask,  \
          const int64_t *__restrict__ writtenRows, float *__restrict__ output, \
          int64_t queryTokens, int64_t queryHeads, int64_t kvHeads,            \
          int64_t cacheCapacity, int64_t writtenRowCount,                      \
          int64_t maskBatchCount, float scale) {                               \
    tokenMajorGqaDevice<D_VAL, true, false>(                                   \
        query, static_cast<const __half *>(keyCache),                          \
        static_cast<const __half *>(valueCache),                               \
        static_cast<const __half *>(mask), writtenRows, output, queryTokens,   \
        queryHeads, kvHeads, cacheCapacity, writtenRowCount, maskBatchCount,   \
        scale, 0);                                                             \
  }

#define HIPEP_DEFINE_TOKEN_MAJOR_GQA_Q8_NATIVE(D_VAL)                          \
  extern "C" __global__ __launch_bounds__(kTmGqaBlock) void                    \
      hipep_native_token_major_gqa_q8_d##D_VAL(                                \
          const float *__restrict__ query, const void *__restrict__ keyCache,  \
          const void *__restrict__ valueCache, const void *__restrict__ mask,  \
          void *__restrict__ output, int64_t queryTokens, int64_t queryHeads,  \
          int64_t kvHeads, int64_t cacheCapacity, int64_t maskBatchCount,      \
          float scale, int32_t sumMode) {                                      \
    tokenMajorGqaDevice<D_VAL, false, true>(                                   \
        query, static_cast<const __half *>(keyCache),                          \
        static_cast<const __half *>(valueCache),                               \
        static_cast<const __half *>(mask), nullptr, output, queryTokens,       \
        queryHeads, kvHeads, cacheCapacity, 0, maskBatchCount, scale,          \
        sumMode);                                                              \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kTmGqaBlock) void                    \
      hipep_native_token_major_gqa_rows_q8_d##D_VAL(                           \
          const float *__restrict__ query, const void *__restrict__ keyCache,  \
          const void *__restrict__ valueCache, const void *__restrict__ mask,  \
          const int64_t *__restrict__ writtenRows, void *__restrict__ output,  \
          int64_t queryTokens, int64_t queryHeads, int64_t kvHeads,            \
          int64_t cacheCapacity, int64_t writtenRowCount,                      \
          int64_t maskBatchCount, float scale, int32_t sumMode) {              \
    tokenMajorGqaDevice<D_VAL, true, true>(                                    \
        query, static_cast<const __half *>(keyCache),                          \
        static_cast<const __half *>(valueCache),                               \
        static_cast<const __half *>(mask), writtenRows, output, queryTokens,   \
        queryHeads, kvHeads, cacheCapacity, writtenRowCount, maskBatchCount,   \
        scale, sumMode);                                                       \
  }

HIPEP_DEFINE_TOKEN_MAJOR_GQA_NATIVE(64)
HIPEP_DEFINE_TOKEN_MAJOR_GQA_NATIVE(80)
HIPEP_DEFINE_TOKEN_MAJOR_GQA_NATIVE(96)
HIPEP_DEFINE_TOKEN_MAJOR_GQA_NATIVE(112)
HIPEP_DEFINE_TOKEN_MAJOR_GQA_NATIVE(128)
HIPEP_DEFINE_TOKEN_MAJOR_GQA_NATIVE(256)

HIPEP_DEFINE_TOKEN_MAJOR_GQA_Q8_NATIVE(64)
HIPEP_DEFINE_TOKEN_MAJOR_GQA_Q8_NATIVE(96)
HIPEP_DEFINE_TOKEN_MAJOR_GQA_Q8_NATIVE(128)
HIPEP_DEFINE_TOKEN_MAJOR_GQA_Q8_NATIVE(256)

#define HIPEP_DEFINE_QK_NORM_ROPE_KV_SCATTER_NATIVE(D_VAL)                     \
  extern "C" __global__ __launch_bounds__(32) void                             \
      hipep_native_qk_norm_rope_kv_scatter_d##D_VAL(                           \
          const float *__restrict__ q, const float *__restrict__ k,            \
          const float *__restrict__ v, const float *__restrict__ qGamma,       \
          const float *__restrict__ kGamma,                                    \
          const float *__restrict__ cosCache,                                  \
          const float *__restrict__ sinCache,                                  \
          const int64_t *__restrict__ kIdxs,                                   \
          const int64_t *__restrict__ vIdxs, void *__restrict__ keyCache,      \
          void *__restrict__ valueCache, float *__restrict__ qOut,             \
          int32_t batchTokens, int32_t qHeads, int32_t kvHeads,                \
          int32_t cacheCapacity, int32_t rotaryDim, float qEps, float kEps) {  \
    qkNormRopeKvScatterDevice<D_VAL, true>(                                    \
        q, k, v, qGamma, kGamma, cosCache, sinCache, kIdxs, vIdxs,             \
        static_cast<__half *>(keyCache), static_cast<__half *>(valueCache),    \
        qOut, batchTokens, qHeads, kvHeads, cacheCapacity, rotaryDim, qEps,    \
        kEps);                                                                 \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(32) void                             \
      hipep_native_qk_norm_norope_kv_scatter_d##D_VAL(                         \
          const float *__restrict__ q, const float *__restrict__ k,            \
          const float *__restrict__ v, const float *__restrict__ qGamma,       \
          const float *__restrict__ kGamma, const int64_t *__restrict__ kIdxs, \
          const int64_t *__restrict__ vIdxs, void *__restrict__ keyCache,      \
          void *__restrict__ valueCache, float *__restrict__ qOut,             \
          int32_t batchTokens, int32_t qHeads, int32_t kvHeads,                \
          int32_t cacheCapacity, float qEps, float kEps) {                     \
    qkNormRopeKvScatterDevice<D_VAL, false>(                                   \
        q, k, v, qGamma, kGamma, nullptr, nullptr, kIdxs, vIdxs,               \
        static_cast<__half *>(keyCache), static_cast<__half *>(valueCache),    \
        qOut, batchTokens, qHeads, kvHeads, cacheCapacity, 0, qEps, kEps);     \
  }

HIPEP_DEFINE_QK_NORM_ROPE_KV_SCATTER_NATIVE(64)
HIPEP_DEFINE_QK_NORM_ROPE_KV_SCATTER_NATIVE(96)
HIPEP_DEFINE_QK_NORM_ROPE_KV_SCATTER_NATIVE(128)
HIPEP_DEFINE_QK_NORM_ROPE_KV_SCATTER_NATIVE(256)
#undef HIPEP_DEFINE_TOKEN_MAJOR_GQA_Q8_NATIVE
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
    int64_t valueDimension, int64_t maxVisible) {
  if (batchCount <= 0 || queryTokens <= 0 || queryHeads <= 0 || kvHeads <= 0 ||
      cacheCapacity <= 0 || queryHeads % kvHeads != 0 || maxVisible < 0 ||
      !hip_token_major_gqa_widths_valid(headDimension, valueDimension))
    return 0;
  // (The value cache's row width moves no scratch.)
  token_major_gqa::TileAttentionArgs args = tileArguments(
      batchCount, queryTokens, queryHeads, kvHeads, cacheCapacity,
      headDimension, valueDimension, headDimension, /*maskBatchCount=*/1);
  // Only the shape matters for the plan; a non-null pointer stands for the
  // mask.
  args.mask = reinterpret_cast<const __half *>(&args);
  args.maxVisible = maxVisible;
  return std::max({token_major_gqa::tileAttentionScratchBytes(args),
                   token_major_gqa::wmmaAttentionScratchBytes(args),
                   token_major_gqa::decodeAttentionScratchBytes(args)});
}

namespace {

/// Checks the call's arguments and runs it on `config`'s kernel, or on the
/// resolved one when `config` is null; `decode` names the streaming decode
/// kernel instead. -1 on invalid arguments, and on a named kernel the call
/// cannot run.
int runAttention(void *stream, const float *query, const void *keyCache,
                 const void *valueCache, const void *mask, float *output,
                 int64_t batchCount, int64_t queryTokens, int64_t queryHeads,
                 int64_t kvHeads, int64_t cacheCapacity,
                 const int64_t *writtenRows, int64_t writtenRowCount,
                 int64_t headDimension, int64_t valueDimension,
                 int64_t valueWidth, int64_t maskBatchCount, float scale,
                 const float *sinks, int64_t maxVisible, void *scratch,
                 size_t scratchSize,
                 const hipdnn_ep::TokenMajorGqaConfig *config,
                 bool decode = false) {
  if (!query || !keyCache || !valueCache || !mask || !output) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_token_major_gqa: null tensor\n");
    return -1;
  }
  if (batchCount <= 0 || queryTokens <= 0 || queryHeads <= 0 || kvHeads <= 0 ||
      cacheCapacity <= 0 || writtenRowCount < 0 ||
      (writtenRows == nullptr) != (writtenRowCount == 0) ||
      !hip_token_major_gqa_widths_valid(headDimension, valueDimension) ||
      valueWidth < valueDimension || queryHeads % kvHeads != 0 ||
      (maskBatchCount != 1 && maskBatchCount != batchCount) ||
      maxVisible < 0 || !std::isfinite(scale) || scale <= 0.0f) {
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
  args.maxVisible = maxVisible;
  args.scratch = scratch;
  args.scratchBytes = scratchSize;
  if (decode) {
    const int status = token_major_gqa::launchDecodeAttention(args);
    return status == token_major_gqa::kTileUnsupported ? -1 : status;
  }
  token_major_gqa::AttentionPlan plan;
  if (config) {
    const hipdnn_ep::TokenMajorGqaRequest request =
        token_major_gqa::autotuneRequest(args);
    if (!hip_token_major_gqa_autotune_config_valid(&request, config))
      return -1;
    plan = token_major_gqa::planOf(*config);
  } else {
    plan = token_major_gqa::planAttention(args);
  }
  int status = plan.kernel == token_major_gqa::AttentionKernel::Wmma
                   ? token_major_gqa::launchWmmaAttention(args)
                   : token_major_gqa::kTileUnsupported;
  if (status == token_major_gqa::kTileUnsupported && config &&
      plan.kernel == token_major_gqa::AttentionKernel::Wmma)
    return -1;
  // A step the tile kernel would take runs on the streaming decode kernel
  // where that takes it (it reads the cache at full bandwidth).
  if (status == token_major_gqa::kTileUnsupported && !config)
    status = token_major_gqa::launchDecodeAttention(args);
  if (status == token_major_gqa::kTileUnsupported)
    status = token_major_gqa::launchTileAttention(args);
  if (status == token_major_gqa::kTileUnsupported) {
    std::fprintf(stderr, "[custom_kernels] hip_token_major_gqa: no tile "
                         "kernel takes this call\n");
    return -1;
  }
  return status;
}

} // namespace

extern "C" int hip_token_major_gqa(
    void *stream, const float *query, const void *keyCache,
    const void *valueCache, const void *mask, float *output,
    int64_t batchCount, int64_t queryTokens, int64_t queryHeads,
    int64_t kvHeads, int64_t cacheCapacity, const int64_t *writtenRows,
    int64_t writtenRowCount, int64_t headDimension, int64_t valueDimension,
    int64_t valueWidth, int64_t maskBatchCount, float scale,
    const float *sinks, int64_t maxVisible, void *scratch,
    size_t scratchSize) {
  return runAttention(stream, query, keyCache, valueCache, mask, output,
                      batchCount, queryTokens, queryHeads, kvHeads,
                      cacheCapacity, writtenRows, writtenRowCount,
                      headDimension, valueDimension, valueWidth,
                      maskBatchCount, scale, sinks, maxVisible, scratch,
                      scratchSize, /*config=*/nullptr);
}

extern "C" int hip_token_major_gqa_configured(
    void *stream, const float *query, const void *keyCache,
    const void *valueCache, const void *mask, float *output,
    int64_t batchCount, int64_t queryTokens, int64_t queryHeads,
    int64_t kvHeads, int64_t cacheCapacity, const int64_t *writtenRows,
    int64_t writtenRowCount, int64_t headDimension, int64_t valueDimension,
    int64_t valueWidth, int64_t maskBatchCount, float scale,
    const float *sinks, int64_t maxVisible, void *scratch, size_t scratchSize,
    int kernel) {
  if (kernel == HIP_TOKEN_MAJOR_GQA_KERNEL_DECODE)
    return runAttention(stream, query, keyCache, valueCache, mask, output,
                        batchCount, queryTokens, queryHeads, kvHeads,
                        cacheCapacity, writtenRows, writtenRowCount,
                        headDimension, valueDimension, valueWidth,
                        maskBatchCount, scale, sinks, maxVisible, scratch,
                        scratchSize, /*config=*/nullptr, /*decode=*/true);
  if (kernel != HIP_TOKEN_MAJOR_GQA_KERNEL_TILE &&
      kernel != HIP_TOKEN_MAJOR_GQA_KERNEL_WMMA)
    return -1;
  const hipdnn_ep::TokenMajorGqaConfig config{
      kernel == HIP_TOKEN_MAJOR_GQA_KERNEL_WMMA
          ? hipdnn_ep::TokenMajorGqaKernel::Wmma
          : hipdnn_ep::TokenMajorGqaKernel::Tile};
  return runAttention(stream, query, keyCache, valueCache, mask, output,
                      batchCount, queryTokens, queryHeads, kvHeads,
                      cacheCapacity, writtenRows, writtenRowCount,
                      headDimension, valueDimension, valueWidth,
                      maskBatchCount, scale, sinks, maxVisible, scratch,
                      scratchSize, &config);
}
#endif
