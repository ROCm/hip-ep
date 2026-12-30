/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Attention heads' rows made ready in one pass: each head RMS-normalized by
// a weight, rotated, and scaled as asked, then written - into a cache or a
// state at row indices, rounded to its type (hip_ggml_set_rows: GGML's
// SET_ROWS, a key cache's write and its RoPE and norm), or as F32 rows
// (hip_ggml_head_norm_rope: a query's norm, RoPE and scale).

#include "hip_custom_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int kMaxThreads = 256;

__device__ void store(__half *row, int64_t column, float value) {
  row[column] = __float2half(value);
}

__device__ void store(float *row, int64_t column, float value) {
  row[column] = value;
}

/// The block's sum of `value`.
__device__ float blockSum(float value, float *partials) {
  for (int offset = warpSize / 2; offset > 0; offset /= 2)
    value += __shfl_xor(value, offset);
  const int wave = threadIdx.x / warpSize;
  const int waves = (blockDim.x + warpSize - 1) / warpSize;
  if (threadIdx.x % warpSize == 0)
    partials[wave] = value;
  __syncthreads();
  float sum = 0.0f;
  for (int w = 0; w < waves; ++w)
    sum += partials[w];
  __syncthreads();
  return sum;
}

struct Transform {
  const float *cos = nullptr; // [tokens, rotary / 2], or null
  const float *sin = nullptr;
  const float *norm = nullptr; // [headWidth], or null
  float epsilon = 0.0f;
  float scale = 1.0f;
  int interleaved = 0;
  int64_t headWidth = 0;
  int64_t rotary = 0; // 0 without cos
};

/// Where a token's heads are in a row: rows `width` apart, a row's first head
/// at its column `offset`, the next `headStride` columns after it.
struct RowLayout {
  int64_t width = 0;
  int64_t offset = 0;
  int64_t headStride = 0;
};

/// A block per head of a token (or per `chunkPairs` pairs of an
/// unnormalized head, a long row taking many blocks): the head's sum of
/// squares when normalized, then each thread's pairs - pair j of the first `rotary` values (adjacent
/// when interleaved, rotary / 2 apart otherwise) turned by the token's
/// angles, or two of the rest as they are - normalized, scaled and stored.
/// Indexed, the token's row goes to row indices[token] of the state, none if
/// out of [0, capacity); otherwise to row `token`. The heads are read where
/// `in` places them and written where `out` does.
template <typename State, bool Indexed>
__global__ void headRowsKernel(const float *__restrict__ rows,
                               const void *__restrict__ indices,
                               int indexBytes, Transform t,
                               State *__restrict__ output, int64_t tokens,
                               RowLayout in, RowLayout out, int64_t capacity,
                               int64_t chunkPairs) {
  __shared__ float partials[kMaxThreads / 32];
  const int64_t chunks = ((t.headWidth + 1) / 2 + chunkPairs - 1) / chunkPairs;
  const int64_t head = blockIdx.x / chunks;
  const int64_t firstPair = (blockIdx.x % chunks) * chunkPairs;
  const int64_t pairs =
      std::min<int64_t>((t.headWidth + 1) / 2, firstPair + chunkPairs);
  const int64_t halfRotary = t.rotary / 2;
  for (int64_t token = blockIdx.y; token < tokens; token += gridDim.y) {
    int64_t slot = token;
    if constexpr (Indexed) {
      slot = indexBytes == 8 ? static_cast<const int64_t *>(indices)[token]
                             : static_cast<const int32_t *>(indices)[token];
      if (slot < 0 || slot >= capacity)
        continue;
    }
    const float *source =
        rows + token * in.width + in.offset + head * in.headStride;
    State *destination =
        output + slot * out.width + out.offset + head * out.headStride;
    float inverseRms = 1.0f;
    if (t.norm) {
      float squares = 0.0f;
      for (int64_t i = threadIdx.x; i < t.headWidth; i += blockDim.x)
        squares += source[i] * source[i];
      inverseRms = rsqrtf(blockSum(squares, partials) /
                              static_cast<float>(t.headWidth) +
                          t.epsilon);
    }
    auto load = [&](int64_t column) {
      const float value = source[column] * inverseRms;
      return t.norm ? value * t.norm[column] : value;
    };
    for (int64_t j = firstPair + threadIdx.x; j < pairs; j += blockDim.x) {
      if (j < halfRotary) {
        const int64_t first = t.interleaved ? 2 * j : j;
        const int64_t second = t.interleaved ? 2 * j + 1 : j + halfRotary;
        const float c = t.cos[token * halfRotary + j];
        const float s = t.sin[token * halfRotary + j];
        const float x0 = load(first);
        const float x1 = load(second);
        store(destination, first, (x0 * c - x1 * s) * t.scale);
        store(destination, second, (x0 * s + x1 * c) * t.scale);
        continue;
      }
      const int64_t column = t.rotary + 2 * (j - halfRotary);
      store(destination, column, load(column) * t.scale);
      if (column + 1 < t.headWidth)
        store(destination, column + 1, load(column + 1) * t.scale);
    }
  }
}

/// The transform's head width: the rotation's or the norm's, else the row.
bool headWidthOf(int64_t width, const float *cos, const float *sin,
                 int64_t ropeHeads, int64_t rotaryDim, const float *norm,
                 int64_t normWidth, Transform &t) {
  if ((cos != nullptr) != (sin != nullptr))
    return false;
  t.headWidth = width;
  if (cos) {
    if (ropeHeads <= 0 || width % ropeHeads != 0 || rotaryDim <= 0 ||
        rotaryDim % 2 != 0 || rotaryDim > width / ropeHeads)
      return false;
    t.headWidth = width / ropeHeads;
    t.rotary = rotaryDim;
  }
  if (norm) {
    if (normWidth <= 0 || width % normWidth != 0 ||
        (cos && normWidth != t.headWidth))
      return false;
    t.headWidth = normWidth;
  }
  t.cos = cos;
  t.sin = sin;
  t.norm = norm;
  return true;
}

template <typename State, bool Indexed>
int launch(void *stream, const float *rows, const void *indices,
           int indexBytes, const Transform &t, State *output, int64_t tokens,
           int64_t heads, const RowLayout &in, const RowLayout &out,
           int64_t capacity) {
  const int64_t pairs = (t.headWidth + 1) / 2;
  const int threads = static_cast<int>(
      std::min<int64_t>(kMaxThreads, (pairs + 31) / 32 * 32));
  // A normalized head is one block's (its sum is); another's pairs are a
  // thread's each.
  const int64_t chunkPairs = t.norm ? pairs : threads;
  const int64_t chunks = (pairs + chunkPairs - 1) / chunkPairs;
  const dim3 grid(static_cast<unsigned>(heads * chunks),
                  static_cast<unsigned>(std::min<int64_t>(tokens, 65535)));
  (void)hipGetLastError();
  headRowsKernel<State, Indexed>
      <<<grid, threads, 0, static_cast<hipStream_t>(stream)>>>(
          rows, indices, indexBytes, t, output, tokens, in, out, capacity,
          chunkPairs);
  return static_cast<int>(hipGetLastError());
}

} // namespace

extern "C" int hip_ggml_set_rows(void *stream, const float *rows,
                                 const void *indices, int index_bytes,
                                 const float *cos, const float *sin,
                                 const float *norm, int64_t norm_width,
                                 float epsilon, void *output, int state_bytes,
                                 int64_t tokens, int64_t width,
                                 int64_t capacity, int interleaved,
                                 int64_t rope_heads, int64_t rotary_dim,
                                 int64_t state_width, int64_t column_offset) {
  Transform t;
  t.epsilon = epsilon;
  t.interleaved = interleaved;
  if (!rows || !indices || !output || (index_bytes != 4 && index_bytes != 8) ||
      (state_bytes != 2 && state_bytes != 4) || tokens < 0 || width <= 0 ||
      capacity < 0 || column_offset < 0 ||
      column_offset + width > state_width ||
      !headWidthOf(width, cos, sin, rope_heads, rotary_dim, norm, norm_width,
                   t)) {
    std::fprintf(stderr, "[custom_kernels] hip_ggml_set_rows: invalid "
                         "arguments\n");
    return -1;
  }
  if (tokens == 0)
    return 0;
  const RowLayout in{width, 0, t.headWidth};
  const RowLayout out{state_width, column_offset, t.headWidth};
  const int64_t heads = width / t.headWidth;
  if (state_bytes == 2)
    return launch<__half, true>(stream, rows, indices, index_bytes, t,
                                static_cast<__half *>(output), tokens, heads,
                                in, out, capacity);
  return launch<float, true>(stream, rows, indices, index_bytes, t,
                             static_cast<float *>(output), tokens, heads, in,
                             out, capacity);
}

extern "C" int hip_ggml_head_norm_rope(void *stream, const float *rows,
                                       const float *cos, const float *sin,
                                       const float *norm, int64_t norm_width,
                                       float epsilon, float scale,
                                       float *output, int64_t tokens,
                                       int64_t width, int interleaved,
                                       int64_t rope_heads, int64_t rotary_dim,
                                       int64_t rows_width,
                                       int64_t rows_offset,
                                       int64_t output_width,
                                       int64_t output_offset) {
  Transform t;
  t.epsilon = epsilon;
  t.scale = scale;
  t.interleaved = interleaved;
  if (!rows || !output || tokens < 0 || width <= 0 ||
      !headWidthOf(width, cos, sin, rope_heads, rotary_dim, norm, norm_width,
                   t) ||
      rows_width % (width / t.headWidth) != 0 || rows_offset < 0 ||
      rows_offset + t.headWidth > rows_width / (width / t.headWidth) ||
      output_width % (width / t.headWidth) != 0 || output_offset < 0 ||
      output_offset + t.headWidth > output_width / (width / t.headWidth)) {
    std::fprintf(stderr, "[custom_kernels] hip_ggml_head_norm_rope: invalid "
                         "arguments\n");
    return -1;
  }
  if (tokens == 0)
    return 0;
  // The heads of a row read from (and written into) wider rows: a head's
  // columns from the offset of its share of the row.
  const int64_t heads = width / t.headWidth;
  const RowLayout in{rows_width, rows_offset, rows_width / heads};
  const RowLayout out{output_width, output_offset, output_width / heads};
  return launch<float, false>(stream, rows, nullptr, 0, t, output, tokens,
                              heads, in, out, tokens);
}
