/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// The kernels of a sparse attention as llama.cpp's ggml path builds it
// (DeepSeek-V3.2's, Qwen3.8's): GGML's LIGHTNING_INDEXER, the indexer's
// scores of each key for each token; TOP_K of more picks than a row's sort
// keeps cheap (a radix selection of each row's k largest); and TOP_K_MASK,
// the mask of the cells the picks keep.

#include "hip_arch_compat.h"
#include "hip_custom_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

namespace {

constexpr int kThreads = 256;

// A row a block: the row minus infinity first, then the kept cells' mask
// values (one value a cell however many picks keep it).
template <typename T>
__global__ void topKMaskKernel(const T *__restrict__ mask,
                               const int32_t *__restrict__ topK,
                               T *__restrict__ output, int64_t cells,
                               int64_t maskRows, int64_t picks,
                               const float *__restrict__ score,
                               int64_t scoreWidth,
                               const int32_t *__restrict__ blocks,
                               int64_t blockCount, int64_t members,
                               const int32_t *__restrict__ extra,
                               int64_t extraWidth, T negativeInfinity) {
  const int64_t row = blockIdx.x;
  T *out = output + row * cells;
  const T *maskRow = mask + (maskRows == 1 ? 0 : row) * cells;
  for (int64_t c = threadIdx.x; c < cells; c += blockDim.x)
    out[c] = negativeInfinity;
  __syncthreads();
  const int64_t pickCount =
      blocks ? blockCount : (score ? scoreWidth : cells);
  const int64_t memberCount = blocks ? members : 1;
  for (int64_t i = threadIdx.x; i < picks * memberCount; i += blockDim.x) {
    const int64_t j = i / memberCount;
    const int32_t p = topK[row * picks + j];
    if (p < 0 || p >= pickCount)
      continue;
    if (score && !(score[row * scoreWidth + p] > -INFINITY))
      continue;
    const int64_t c = blocks ? blocks[p * members + i % memberCount] : p;
    if (c >= 0 && c < cells)
      out[c] = maskRow[c];
  }
  if (extra)
    for (int64_t j = threadIdx.x; j < extraWidth; j += blockDim.x) {
      const int64_t c = extra[row * extraWidth + j];
      if (c >= 0 && c < cells)
        out[c] = maskRow[c];
    }
}

} // namespace

extern "C" int hip_top_k_mask(void *stream, const void *mask,
                              const int32_t *top_k, void *output, int64_t rows,
                              int64_t cells, int64_t mask_rows, int64_t picks,
                              const float *score, int64_t score_width,
                              const int32_t *blocks, int64_t block_count,
                              int64_t members, const int32_t *extra,
                              int64_t extra_width, int element_bytes) {
  if (!mask || !top_k || !output || rows < 0 || cells < 0 || picks < 0 ||
      (mask_rows != 1 && mask_rows != rows) ||
      (element_bytes != 2 && element_bytes != 4) ||
      rows > static_cast<int64_t>(UINT32_MAX)) {
    std::fprintf(stderr, "[custom_kernels] hip_top_k_mask: invalid "
                         "arguments\n");
    return -1;
  }
  if (rows == 0 || cells == 0)
    return 0;
  hipStream_t s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  if (element_bytes == 2)
    hipLaunchKernelGGL(topKMaskKernel<__half>, dim3(static_cast<unsigned>(rows)),
                       dim3(kThreads), 0, s, static_cast<const __half *>(mask),
                       top_k, static_cast<__half *>(output), cells, mask_rows,
                       picks, score, score_width, blocks, block_count, members,
                       extra, extra_width, __float2half(-INFINITY));
  else
    hipLaunchKernelGGL(topKMaskKernel<float>, dim3(static_cast<unsigned>(rows)),
                       dim3(kThreads), 0, s, static_cast<const float *>(mask),
                       top_k, static_cast<float *>(output), cells, mask_rows,
                       picks, score, score_width, blocks, block_count, members,
                       extra, extra_width, -INFINITY);
  return static_cast<int>(hipGetLastError());
}

namespace {

__device__ inline float toFloat(float value) { return value; }
__device__ inline float toFloat(__half value) { return __half2float(value); }

// A few tokens (a decode step): a wave scores a key for token blockIdx.y,
// its lanes over the key's row (read whole, coalesced), the token's queries
// and weights in shared memory.
constexpr int kFewThreads = 256;
constexpr int kFewKeys = kFewThreads / 32;
constexpr int kHeadGroup = 4;

template <typename K, typename M>
__global__ void __launch_bounds__(kFewThreads)
    indexerFewTokensKernel(const float *__restrict__ q,
                           const K *__restrict__ k,
                           const float *__restrict__ weights,
                           const M *__restrict__ mask,
                           float *__restrict__ output, int heads, int width,
                           int64_t keys, int maskRows) {
  extern __shared__ float shared[];
  float *queries = shared;
  float *headWeights = shared + heads * width;
  const int64_t token = blockIdx.y;
  for (int i = threadIdx.x; i < heads * width; i += kFewThreads)
    queries[i] = q[token * heads * width + i];
  for (int i = threadIdx.x; i < heads; i += kFewThreads)
    headWeights[i] = weights[token * heads + i];
  __syncthreads();
  const int lane = threadIdx.x % 32;
  const int64_t key =
      static_cast<int64_t>(blockIdx.x) * kFewKeys + threadIdx.x / 32;
  if (key >= keys)
    return;
  const K *row = k + key * width;
  float score = 0.f;
  for (int h0 = 0; h0 < heads; h0 += kHeadGroup) {
    float dots[kHeadGroup] = {};
    for (int d = lane; d < width; d += 32) {
      const float value = toFloat(row[d]);
#pragma unroll
      for (int j = 0; j < kHeadGroup; ++j)
        if (h0 + j < heads)
          dots[j] += queries[(h0 + j) * width + d] * value;
    }
#pragma unroll
    for (int j = 0; j < kHeadGroup; ++j) {
      float dot = dots[j];
      for (int offset = 16; offset > 0; offset >>= 1)
        dot += __shfl_xor(dot, offset, 32);
      if (h0 + j < heads)
        score += headWeights[h0 + j] * fmaxf(dot, 0.f);
    }
  }
  if (lane == 0) {
    const int64_t maskRow = maskRows == 1 ? 0 : token;
    output[token * keys + key] = score + toFloat(mask[maskRow * keys + key]);
  }
}

// The gfx11 WMMA encoding (16-half fragments): gfx117x is numbered gfx11 but
// only has the gfx12-style encoding (hip_arch_compat.h), so it keeps the
// generic kernel, as on the host side (wmmaDevice).
#if defined(__HIP_DEVICE_COMPILE__) && HIPDNN_HAS_WMMA && !HIPDNN_WMMA_GFX12
#define HIP_INDEXER_WMMA 1
#endif

typedef _Float16 Half16 __attribute__((ext_vector_type(16)));
typedef float Float8 __attribute__((ext_vector_type(8)));

// Many tokens of an f16 key cache, heads dividing 16, width 128 (RDNA3's
// WMMA): the 16 rows of a tile are 16 / Heads tokens' heads, its 16 columns
// keys; a wave takes four such tiles of keys, a block four waves.
constexpr int kWmmaWidth = 128;
constexpr int kWmmaWaves = 4;
constexpr int kWmmaKeysPerWave = 64;

template <typename M, int Heads>
__global__ void __launch_bounds__(kWmmaWaves * 32)
    indexerWmmaKernel(const float *__restrict__ q, const __half *__restrict__ k,
                      const float *__restrict__ weights,
                      const M *__restrict__ mask, float *__restrict__ output,
                      int64_t tokens, int64_t keys, int maskRows) {
#if defined(HIP_INDEXER_WMMA)
  constexpr int tileTokens = 16 / Heads;
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  const int64_t token0 = static_cast<int64_t>(blockIdx.y) * tileTokens;
  const int64_t keyBase =
      (static_cast<int64_t>(blockIdx.x) * kWmmaWaves + wave) * kWmmaKeysPerWave;
  // This lane's row of A: (token, head).
  const int row = lane % 16;
  const int64_t rowToken = token0 + row / Heads;
  const float *queryRow =
      rowToken < tokens ? q + (rowToken * Heads + row % Heads) * kWmmaWidth
                        : nullptr;
  Float8 acc[4] = {};
  for (int k0 = 0; k0 < kWmmaWidth; k0 += 16) {
    // The query as the sum of two halves (the key is f16 already): the
    // products keep F32's precision.
    Half16 a, aLow;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const float value = queryRow ? queryRow[k0 + i] : 0.f;
      a[i] = static_cast<_Float16>(value);
      aLow[i] = static_cast<_Float16>(value - static_cast<float>(a[i]));
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const int64_t key = keyBase + s * 16 + lane % 16;
      Half16 b;
      if (key < keys) {
        b = *reinterpret_cast<const Half16 *>(k + key * kWmmaWidth + k0);
      } else {
#pragma unroll
        for (int i = 0; i < 16; ++i)
          b[i] = _Float16(0);
      }
      acc[s] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[s]);
      acc[s] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aLow, b, acc[s]);
    }
  }
  // Lane l holds rows 2 e + l / 16 of column l % 16: half of each token's
  // heads, the other half in lane l ^ 16.
#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const int64_t key = keyBase + s * 16 + lane % 16;
    float partial[tileTokens] = {};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int r = 2 * e + lane / 16;
      const int t = r / Heads;
      const int64_t token = token0 + t;
      if (token < tokens)
        partial[t] += weights[token * Heads + r % Heads] * fmaxf(acc[s][e], 0.f);
    }
#pragma unroll
    for (int t = 0; t < tileTokens; ++t)
      partial[t] += __shfl_xor(partial[t], 16, 32);
    if (lane < 16 && key < keys) {
#pragma unroll
      for (int t = 0; t < tileTokens; ++t) {
        const int64_t token = token0 + t;
        if (token < tokens) {
          const int64_t maskRow = maskRows == 1 ? 0 : token;
          output[token * keys + key] =
              partial[t] + toFloat(mask[maskRow * keys + key]);
        }
      }
    }
  }
#endif
}

// Many tokens (a prompt): a block scores kTileKeys keys for kTileTokens
// tokens, the keys' rows widened in shared memory and a group of kHeadGroup
// heads of the tokens' queries at a time, four values of a row read at
// once. Thread i takes key i % kTileKeys and kTokensPerThread tokens from
// kTokensPerThread * (i / kTileKeys).
constexpr int kTileThreads = 256;
constexpr int kTileKeys = 64;
constexpr int kTileTokens = 8;
constexpr int kTokensPerThread = kTileTokens * kTileKeys / kTileThreads;
constexpr int kMaxWidth = 128;
// (A key row's stride in shared memory, W + 4: whole float4s, not a
// multiple of the banks' width.)

template <typename K, typename M, int W>
__global__ void __launch_bounds__(kTileThreads)
    indexerTileKernel(const float *__restrict__ q, const K *__restrict__ k,
                      const float *__restrict__ weights,
                      const M *__restrict__ mask, float *__restrict__ output,
                      int64_t tokens, int heads, int64_t keys, int maskRows) {
  constexpr int width = W;
  constexpr int kStride = W + 4;
  __shared__ float4 keyRows[kTileKeys * kStride / 4];
  __shared__ float4 queries[kTileTokens * kHeadGroup * W / 4];
  __shared__ float headWeights[kTileTokens * kHeadGroup];
  constexpr int quads = W / 4;
  const int64_t key0 = static_cast<int64_t>(blockIdx.x) * kTileKeys;
  const int64_t token0 = static_cast<int64_t>(blockIdx.y) * kTileTokens;
  float *keyValues = reinterpret_cast<float *>(keyRows);
  for (int i = threadIdx.x; i < kTileKeys * width; i += kTileThreads) {
    const int key = i / width;
    const int d = i - key * width;
    keyValues[key * kStride + d] =
        key0 + key < keys ? toFloat(k[(key0 + key) * width + d]) : 0.f;
  }
  const int key = threadIdx.x % kTileKeys;
  const int firstToken = threadIdx.x / kTileKeys * kTokensPerThread;
  float scores[kTokensPerThread] = {};
  for (int h0 = 0; h0 < heads; h0 += kHeadGroup) {
    const int groupHeads = min(kHeadGroup, heads - h0);
    __syncthreads();
    float *queryValues = reinterpret_cast<float *>(queries);
    for (int i = threadIdx.x; i < kTileTokens * kHeadGroup * width;
         i += kTileThreads) {
      const int t = i / (kHeadGroup * width);
      const int j = (i / width) % kHeadGroup;
      const int d = i % width;
      queryValues[i] = token0 + t < tokens && j < groupHeads
                           ? q[((token0 + t) * heads + h0 + j) * width + d]
                           : 0.f;
    }
    for (int i = threadIdx.x; i < kTileTokens * kHeadGroup; i += kTileThreads) {
      const int t = i / kHeadGroup;
      const int j = i % kHeadGroup;
      headWeights[i] = token0 + t < tokens && j < groupHeads
                           ? weights[(token0 + t) * heads + h0 + j]
                           : 0.f;
    }
    __syncthreads();
    float dots[kTokensPerThread][kHeadGroup] = {};
    const float4 *row = keyRows + key * (kStride / 4);
    for (int c = 0; c < quads; ++c) {
      const float4 value = row[c];
#pragma unroll
      for (int t = 0; t < kTokensPerThread; ++t)
#pragma unroll
        for (int j = 0; j < kHeadGroup; ++j) {
          const float4 query =
              queries[((firstToken + t) * kHeadGroup + j) * quads + c];
          dots[t][j] += query.x * value.x + query.y * value.y +
                        query.z * value.z + query.w * value.w;
        }
    }
#pragma unroll
    for (int t = 0; t < kTokensPerThread; ++t)
#pragma unroll
      for (int j = 0; j < kHeadGroup; ++j)
        scores[t] += headWeights[(firstToken + t) * kHeadGroup + j] *
                     fmaxf(dots[t][j], 0.f);
  }
  if (key0 + key >= keys)
    return;
#pragma unroll
  for (int t = 0; t < kTokensPerThread; ++t) {
    const int64_t token = token0 + firstToken + t;
    if (token < tokens) {
      const int64_t maskRow = maskRows == 1 ? 0 : token;
      output[token * keys + key0 + key] =
          scores[t] + toFloat(mask[maskRow * keys + key0 + key]);
    }
  }
}

// Tokens up to this take the few-tokens kernel.
constexpr int64_t kFewTokens = 4;

/// Whether the current device runs RDNA3's WMMA encoding (gfx11 but not
/// gfx117x, which has only the gfx12-style one).
bool wmmaDevice() {
  int device = 0;
  hipDeviceProp_t properties;
  if (hipGetDevice(&device) != hipSuccess ||
      hipGetDeviceProperties(&properties, device) != hipSuccess)
    return false;
  return std::strncmp(properties.gcnArchName, "gfx11", 5) == 0 &&
         std::strncmp(properties.gcnArchName, "gfx117", 6) != 0;
}

template <typename K, typename M>
__global__ void indexerGeneralKernel(const float *queries, const K *keysData,
                                     const float *weights, const M *mask,
                                     float *output, int64_t tokens,
                                     int64_t heads, int64_t width,
                                     int64_t keys, int64_t maskRows) {
  for (int64_t token = blockIdx.y; token < tokens; token += gridDim.y) {
    for (int64_t key = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         key < keys; key += static_cast<int64_t>(gridDim.x) * blockDim.x) {
      float score = 0;
      for (int64_t head = 0; head < heads; ++head) {
        const int64_t row = token * heads + head;
        float dot = 0;
        for (int64_t col = 0; col < width; ++col)
          dot += queries[row * width + col] * toFloat(keysData[key * width + col]);
        score += weights[row] * fmaxf(dot, 0.f);
      }
      output[token * keys + key] = score + toFloat(mask[(maskRows == 1 ? 0 : token) * keys + key]);
    }
  }
}

template <typename K, typename M>
void launchIndexer(hipStream_t stream, const float *q, const void *k,
                   const float *weights, const void *mask, float *output,
                   int64_t tokens, int64_t heads, int64_t width, int64_t keys,
                   int64_t maskRows) {
  const auto *kk = static_cast<const K *>(k);
  const auto *mm = static_cast<const M *>(mask);
  if (width > kMaxWidth || heads > 12288 / (width + 1) || tokens > 65535) {
    const dim3 grid(keys > 128 * 65535 ? 65535 : (keys + 127) / 128,
                    tokens > 65535 ? 65535 : tokens);
    hipLaunchKernelGGL((indexerGeneralKernel<K, M>), grid, dim3(128), 0,
                       stream, q, kk, weights, mm, output, tokens, heads,
                       width, keys, maskRows);
    return;
  }
  if constexpr (std::is_same_v<K, __half>) {
    const auto wmma = [&](auto kernel, int tileTokens) {
      const dim3 grid(
          static_cast<unsigned>(
              (keys + kWmmaWaves * kWmmaKeysPerWave - 1) /
              (kWmmaWaves * kWmmaKeysPerWave)),
          static_cast<unsigned>((tokens + tileTokens - 1) / tileTokens));
      hipLaunchKernelGGL(kernel, grid, dim3(kWmmaWaves * 32), 0, stream, q,
                         kk, weights, mm, output, tokens, keys, maskRows);
    };
    if (tokens > kFewTokens && width == kWmmaWidth && wmmaDevice()) {
      switch (heads) {
      case 1: return wmma(indexerWmmaKernel<M, 1>, 16);
      case 2: return wmma(indexerWmmaKernel<M, 2>, 8);
      case 4: return wmma(indexerWmmaKernel<M, 4>, 4);
      case 8: return wmma(indexerWmmaKernel<M, 8>, 2);
      case 16: return wmma(indexerWmmaKernel<M, 16>, 1);
      default: break;
      }
    }
  }
  if (tokens <= kFewTokens || width != kMaxWidth) {
    const dim3 grid(
        static_cast<unsigned>((keys + kFewKeys - 1) / kFewKeys),
        static_cast<unsigned>(tokens));
    const size_t sharedBytes =
        static_cast<size_t>(heads) * (width + 1) * sizeof(float);
    hipLaunchKernelGGL((indexerFewTokensKernel<K, M>), grid, dim3(kFewThreads),
                       sharedBytes, stream, q, kk, weights, mm, output, heads,
                       width, keys, maskRows);
    return;
  }
  const dim3 grid(
      static_cast<unsigned>((keys + kTileKeys - 1) / kTileKeys),
      static_cast<unsigned>((tokens + kTileTokens - 1) / kTileTokens));
  hipLaunchKernelGGL((indexerTileKernel<K, M, kMaxWidth>), grid,
                     dim3(kTileThreads), 0, stream, q, kk, weights, mm, output,
                     tokens, heads, keys, maskRows);
}

} // namespace

extern "C" int hip_lightning_indexer(void *stream, const float *q,
                                     const void *k, const float *weights,
                                     const void *mask, float *output,
                                     int64_t tokens, int64_t heads,
                                     int64_t width, int64_t keys,
                                     int64_t mask_rows, int k_bytes,
                                     int mask_bytes) {
  if (!q || !k || !weights || !mask || !output || tokens < 0 || keys < 0 ||
      heads <= 0 || width <= 0 ||
      (k_bytes != 2 && k_bytes != 4) ||
      (mask_bytes != 2 && mask_bytes != 4) ||
      (mask_rows != 1 && mask_rows != tokens)) {
    fprintf(stderr, "[custom_kernels] hip_lightning_indexer: invalid "
                    "arguments\n");
    return -1;
  }
  if (tokens == 0 || keys == 0)
    return 0;
  hipStream_t s = static_cast<hipStream_t>(stream);
  const int64_t h = heads, d = width, r = mask_rows;
  (void)hipGetLastError();
  if (k_bytes == 2 && mask_bytes == 2)
    launchIndexer<__half, __half>(s, q, k, weights, mask, output, tokens, h, d,
                                  keys, r);
  else if (k_bytes == 2)
    launchIndexer<__half, float>(s, q, k, weights, mask, output, tokens, h, d,
                                 keys, r);
  else if (mask_bytes == 2)
    launchIndexer<float, __half>(s, q, k, weights, mask, output, tokens, h, d,
                                 keys, r);
  else
    launchIndexer<float, float>(s, q, k, weights, mask, output, tokens, h, d,
                                keys, r);
  const hipError_t error = hipGetLastError();
  if (error != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_lightning_indexer failed: %s\n",
            hipGetErrorString(error));
  return static_cast<int>(error);
}

namespace {

constexpr int kSelectThreads = 256;

/// An F32's bits, ordered as the values are: -0 below +0, positive NaNs above
/// +infinity, negative NaNs below -infinity, NaN payloads distinct.
__device__ inline uint32_t orderedBits(float value) {
  const uint32_t bits = __float_as_uint(value);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

/// Row blockIdx.x's k largest: the k-th largest's bits found a byte at a
/// time from the top (a histogram of the elements that agree so far), then
/// every larger element and as many equal ones as k leaves - the equal ones of
/// the lowest indices, and every pick at the slot of its index order, so the
/// selection and its order do not depend on the order the threads run in (a
/// tie at the k-th value otherwise picked a different set from run to run).
__global__ void __launch_bounds__(kSelectThreads)
    selectTopKKernel(const float *__restrict__ input,
                     int32_t *__restrict__ output, int64_t n, int64_t k) {
  const float *row = input + static_cast<int64_t>(blockIdx.x) * n;
  int32_t *picks = output + static_cast<int64_t>(blockIdx.x) * k;
  __shared__ uint32_t histogram[256];
  __shared__ uint32_t sharedPrefix, sharedMask, sharedRemaining;
  // one entry per wave (wave 32 or 64)
  __shared__ uint32_t waveLarger[kSelectThreads / 32], waveEqual[kSelectThreads / 32];
  uint32_t prefix = 0, mask = 0, remaining = static_cast<uint32_t>(k);
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (int i = threadIdx.x; i < 256; i += kSelectThreads)
      histogram[i] = 0;
    __syncthreads();
    for (int64_t i = threadIdx.x; i < n; i += kSelectThreads) {
      const uint32_t bits = orderedBits(row[i]);
      if ((bits & mask) == prefix)
        atomicAdd(&histogram[(bits >> shift) & 255u], 1u);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      uint32_t taken = 0;
      int digit = 255;
      for (; digit > 0; --digit) {
        if (taken + histogram[digit] >= remaining)
          break;
        taken += histogram[digit];
      }
      sharedPrefix = prefix | (static_cast<uint32_t>(digit) << shift);
      sharedMask = mask | (255u << shift);
      sharedRemaining = remaining - taken;
    }
    __syncthreads();
    prefix = sharedPrefix;
    mask = sharedMask;
    remaining = sharedRemaining;
  }
  // `prefix` is the k-th largest's bits; `remaining` of its equals are kept.
  // A tile of kSelectThreads elements at a time, in index order: each wave's
  // ballots of the larger and equal flags give a lane its rank in the wave,
  // the waves' counts (one exchange through shared memory) the wave's offset,
  // so every pick gets the slot of its index order.
  const uint32_t larger = static_cast<uint32_t>(k) - remaining;
  const int lane = static_cast<int>(threadIdx.x % warpSize);
  const int wave = static_cast<int>(threadIdx.x / warpSize);
  const int waves = static_cast<int>(kSelectThreads / warpSize);
  const uint64_t lanesBelow = (uint64_t{1} << lane) - 1;
  uint32_t aboveBase = 0, equalBase = 0;
  for (int64_t tile = 0; tile < n; tile += kSelectThreads) {
    const int64_t i = tile + threadIdx.x;
    bool isLarger = false, isEqual = false;
    if (i < n) {
      const uint32_t bits = orderedBits(row[i]);
      isLarger = bits > prefix;
      isEqual = bits == prefix;
    }
    const uint64_t largerLanes = __ballot(isLarger);
    const uint64_t equalLanes = __ballot(isEqual);
    if (lane == 0) {
      waveLarger[wave] = static_cast<uint32_t>(__popcll(largerLanes));
      waveEqual[wave] = static_cast<uint32_t>(__popcll(equalLanes));
    }
    __syncthreads();
    uint32_t largerBefore = static_cast<uint32_t>(__popcll(largerLanes & lanesBelow));
    uint32_t equalBefore = static_cast<uint32_t>(__popcll(equalLanes & lanesBelow));
    uint32_t largerTotal = 0, equalTotal = 0;
    for (int w = 0; w < waves; ++w) {
      if (w < wave) {
        largerBefore += waveLarger[w];
        equalBefore += waveEqual[w];
      }
      largerTotal += waveLarger[w];
      equalTotal += waveEqual[w];
    }
    if (isLarger) {
      picks[aboveBase + largerBefore] = static_cast<int32_t>(i);
    } else if (isEqual) {
      const uint32_t slot = equalBase + equalBefore;
      if (slot < remaining)
        picks[larger + slot] = static_cast<int32_t>(i);
    }
    aboveBase += largerTotal;
    equalBase += equalTotal;
    __syncthreads();
  }
}

} // namespace

extern "C" int hip_select_top_k(void *stream, const float *input,
                                int32_t *output, int64_t rows, int64_t n,
                                int64_t k) {
  if (!input || !output || rows < 0 || n < 0 || k < 0 || k > n ||
      rows > 0x7fffffff || n > 0x7fffffff) {
    fprintf(stderr, "[custom_kernels] hip_select_top_k: invalid arguments\n");
    return -1;
  }
  if (rows == 0 || k == 0)
    return 0;
  (void)hipGetLastError();
  hipLaunchKernelGGL(selectTopKKernel, dim3(static_cast<unsigned>(rows)),
                     dim3(kSelectThreads), 0, static_cast<hipStream_t>(stream),
                     input, output, n, k);
  const hipError_t error = hipGetLastError();
  if (error != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_select_top_k failed: %s\n",
            hipGetErrorString(error));
  return static_cast<int>(error);
}
