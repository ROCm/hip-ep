/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// llama.cpp's tiled flash attention (ggml-cuda/fattn-tile.cuh) behind the
// hip_token_major_gqa contract. Internal to the kernel library:
// hip_token_major_gqa validates its arguments, then runs each call here.

#ifndef HIP_TOKEN_MAJOR_GQA_TILE_H
#define HIP_TOKEN_MAJOR_GQA_TILE_H

#include "../autotune/token_major_gqa/token_major_gqa_autotune.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace token_major_gqa {

struct TileAttentionArgs {
  hipStream_t stream;
  const float *query;     // [B][T][H][D]
  const __half *keyCache; // [B][capacity][G][D]
  // [B][capacity][G][valueWidth], of which the first valueDimension columns
  // are the values.
  const __half *valueCache;
  const __half *mask; // [maskBatchCount][T][capacity] additive, or null
  float *output;      // [B][T][H][valueDimension]
  int64_t batchCount;
  int64_t queryTokens;
  int64_t queryHeads;
  int64_t kvHeads;
  int64_t cacheCapacity;
  int64_t liveKeys;
  const int64_t *writtenRows;
  int64_t writtenRowCount;
  int64_t headDimension;
  int64_t valueDimension;
  int64_t valueWidth;
  int64_t maskBatchCount;
  float scale;
  const float *sinks; // [H], or null
  // The most keys any query's mask row leaves visible (finite), or 0 when
  // unknown: a bound well under the capacity reads only the visible rows.
  int64_t maxVisible;
  void *scratch;
  size_t scratchBytes;
};

// Runs the call on llama.cpp's tile kernel. Returns 0 on success, a HIP
// error code on a launch failure, and kTileUnsupported when this path has no
// instantiation for the shape.
constexpr int kTileUnsupported = -2;
int launchTileAttention(const TileAttentionArgs &args);

// The matrix-core (WMMA, RDNA3) kernel's instantiations

// Whether the WMMA kernel has an instantiation for keys and values this
// wide, whether it takes the call, and runs it there: kTileUnsupported when
// it does not. A call whose rows are too few to fill the device splits its
// keys over blocks, whose partial results take the scratch
// wmmaAttentionScratchBytes names (else none) and are merged by
// launchSplitCombine.
bool wmmaWidths(int64_t keyWidth, int64_t valueWidth);
bool wmmaAttentionTakes(const TileAttentionArgs &args);
size_t wmmaAttentionScratchBytes(const TileAttentionArgs &args);
int launchWmmaAttention(const TileAttentionArgs &args);

// The streaming decode kernel (token_major_gqa_decode.hip): whether it takes
// the call - a step of few query rows a KV head over a cache of keys and
// values of one width - the scratch its split results take, and the launch
// (kTileUnsupported when it does not take the call).
bool decodeAttentionTakes(const TileAttentionArgs &args);
size_t decodeAttentionScratchBytes(const TileAttentionArgs &args);
int launchDecodeAttention(const TileAttentionArgs &args);

// The most key splits (the tile kernel's parallel blocks) the merge reads.
constexpr int kMaxCombinedSplits = 64;
// Merges `splits` partial results of each output row - their unnormalized
// sums at parts[(row * splits + s) * valueDimension] and (max, sum) pairs at
// meta[row * splits + s], split s having taken key tiles s, s + splits, ...
// of `keyTile` keys - into the call's output, its sinks joining the softmax.
int launchSplitCombine(const TileAttentionArgs &args, const float *parts,
                       const float2 *meta, int splits, int keyTile);

// Which kernel runs a call (token_major_gqa_plan.hip): the autotune
// resolver's choice (autotune/token_major_gqa), from the measured table for
// the device or its heuristic - the WMMA kernel for steps of 16 tokens or
// more it takes, llama.cpp's tile kernel otherwise.
enum class AttentionKernel { Tile, Wmma };
struct AttentionPlan {
  AttentionKernel kernel = AttentionKernel::Tile;
};
AttentionPlan planAttention(const TileAttentionArgs &args);
// The call's autotune request, and the plan of an autotune config.
hipdnn_ep::TokenMajorGqaRequest autotuneRequest(const TileAttentionArgs &args);
AttentionPlan planOf(const hipdnn_ep::TokenMajorGqaConfig &config);

// The scratch launchTileAttention wants for the call (it runs with less, down
// to two parallel blocks), or 0 when it does not take the call.
size_t tileAttentionScratchBytes(const TileAttentionArgs &args);

} // namespace token_major_gqa

#endif // HIP_TOKEN_MAJOR_GQA_TILE_H
