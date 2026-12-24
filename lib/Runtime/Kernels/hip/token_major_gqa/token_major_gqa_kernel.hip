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

#include "hip_custom_kernels.h"
#include "hip/token_major_gqa_abi.h"

#include "token_major_gqa_tile.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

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
