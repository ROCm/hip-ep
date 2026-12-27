/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The Q4_K, Q5_K and Q6_K decodes follow dequantize_row_q4_K,
// dequantize_row_q5_K and dequantize_row_q6_K in ggml/src/ggml-quants.c of
// llama.cpp at commit 1623d8ce47bc0bee9757068780c23ca7abd45160. llama.cpp is
// Copyright (c) 2023-2026 The ggml authors and is distributed under the MIT
// License; see lib/Runtime/Kernels/licenses/llama.cpp/LICENSE.

//===- kquant_get_rows_kernel.hip - rows of a packed table, decoded ------===//
//
// GGML's GET_ROWS of a packed table (a draft's selector embeddings): each
// selected row decoded to F32. A thread decodes one 32-value group: through
// the group view the products read (kquant_group_view.h), or, for Q4_K, Q5_K
// and Q6_K, which have no group view, value by value.
//
//===----------------------------------------------------------------------===//

#include "hip_custom_kernels.h"
#include "kquant_group_view.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

using namespace kquant_view;

constexpr int kThreads = 64;
constexpr int kGroupValues = 32;

using Q4KBlock = hip_kquant_q4_k_block_t;
using Q5KBlock = hip_kquant_q5_k_block_t;
using Q6KBlock = hip_kquant_q6_k_block_t;

/// Q4_K's six-bit scale and minimum of 32-value group `group` (0-7).
__device__ __forceinline__ void q4kScaleMin(const uint8_t *packed, int group,
                                            int &scale, int &minimum) {
  if (group < 4) {
    scale = packed[group] & 0x3f;
    minimum = packed[group + 4] & 0x3f;
    return;
  }
  scale = (packed[group + 4] & 0x0f) | ((packed[group - 4] >> 6) << 4);
  minimum = (packed[group + 4] >> 4) | ((packed[group] >> 6) << 4);
}

__device__ __forceinline__ void decodeGroup(const Q4KBlock &block, int group,
                                            float *values) {
  int scale, minimum;
  q4kScaleMin(block.scales, group, scale, minimum);
  const float factor = halfToFloat(block.d) * static_cast<float>(scale);
  const float offset = halfToFloat(block.dmin) * static_cast<float>(minimum);
  // Groups 2j and 2j + 1 are the low and high nibbles of the same 32 bytes.
  const uint8_t *quants = block.qs + (group / 2) * 32;
  const int shift = (group & 1) * 4;
#pragma unroll
  for (int i = 0; i < kGroupValues; ++i)
    values[i] =
        factor * static_cast<float>((quants[i] >> shift) & 0x0f) - offset;
}

__device__ __forceinline__ void decodeGroup(const Q5KBlock &block, int group,
                                            float *values) {
  int scale, minimum;
  q4kScaleMin(block.scales, group, scale, minimum);
  const float factor = halfToFloat(block.d) * static_cast<float>(scale);
  const float offset = halfToFloat(block.dmin) * static_cast<float>(minimum);
  const uint8_t *quants = block.qs + (group / 2) * 32;
  const int shift = (group & 1) * 4;
#pragma unroll
  for (int i = 0; i < kGroupValues; ++i) {
    // The fifth bit of value i of every group is bit `group` of qh[i].
    const int high = (block.qh[i] >> group) & 1;
    values[i] = factor * static_cast<float>(((quants[i] >> shift) & 0x0f) |
                                            (high << 4)) -
                offset;
  }
}

__device__ __forceinline__ void decodeGroup(const Q6KBlock &block, int group,
                                            float *values) {
  // Each 128 values are four 32-value quarters: low nibbles of ql 0-31 and
  // 32-63, then their high nibbles, each with two bits of qh's 32 bytes.
  const int half = group / 4;
  const int quarter = group % 4;
  const uint8_t *low = block.ql + half * 64 + (quarter & 1) * 32;
  const uint8_t *high = block.qh + half * 32;
  const int lowShift = (quarter / 2) * 4;
  const float d = halfToFloat(block.d);
#pragma unroll
  for (int i = 0; i < kGroupValues; ++i) {
    const int quant = (((low[i] >> lowShift) & 0x0f) |
                       (((high[i] >> (2 * quarter)) & 0x03) << 4)) -
                      32;
    values[i] = d * static_cast<float>(block.scales[group * 2 + i / 16]) *
                static_cast<float>(quant);
  }
}

/// A group view's values: factor * scale * quant (+ the half's offset).
template <typename Block>
__device__ __forceinline__ void decodeGroup(const Block &block, int group,
                                            float *values) {
  GroupView view;
  unpackGroup(block, group, view);
#pragma unroll
  for (int i = 0; i < kGroupValues; ++i) {
    const int quant = static_cast<int8_t>(view.words[i / 4] >> (8 * (i % 4)));
    values[i] = view.factor * static_cast<float>(view.scale[i / 16] * quant);
    if (view.hasOffset)
      values[i] += view.offset[i / 16];
  }
}

template <typename Block>
static __device__ __forceinline__ void
getRowsDevice(const Block *__restrict__ table,
              const int32_t *__restrict__ indices, float *__restrict__ output,
              int64_t rowCount, int64_t width, int *errorFlag) {
  constexpr int kBlockValues = BlockTraits<Block>::values;
  constexpr int kGroupsPerBlock = kBlockValues / kGroupValues;
  const int64_t selected = blockIdx.y;
  const int64_t group =
      static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x;
  const int64_t groupsPerRow = width / kGroupValues;
  if (group >= groupsPerRow)
    return;
  float *values = output + selected * width + group * kGroupValues;
  const int32_t row = indices[selected];
  if (row < 0 || row >= rowCount) {
    if (errorFlag && group == 0)
      atomicCAS(errorFlag, 0, -1);
#pragma unroll
    for (int i = 0; i < kGroupValues; ++i)
      values[i] = __int_as_float(0x7fc00000);
    return;
  }
  const Block &block = table[row * (width / kBlockValues) +
                             group / kGroupsPerBlock];
  float decoded[kGroupValues];
  decodeGroup(block, static_cast<int>(group % kGroupsPerBlock), decoded);
#pragma unroll
  for (int i = 0; i < kGroupValues; i += 4)
    *reinterpret_cast<float4 *>(values + i) =
        make_float4(decoded[i], decoded[i + 1], decoded[i + 2],
                    decoded[i + 3]);
}

#if !defined(HIP_EP_DEVICE_ONLY)
template <typename Block>
__global__ void __launch_bounds__(kThreads)
    getRowsKernel(const Block *__restrict__ table,
                  const int32_t *__restrict__ indices,
                  float *__restrict__ output, int64_t rowCount, int64_t width,
                  int *errorFlag) {
  getRowsDevice<Block>(table, indices, output, rowCount, width, errorFlag);
}

template <typename Block>
int launch(void *stream, const void *table, const int32_t *indices,
           float *output, int64_t indexCount, int64_t rowCount, int64_t width,
           int *errorFlag) {
  const int64_t groups = width / kGroupValues;
  const int64_t blocksX = (groups + kThreads - 1) / kThreads;
  if (indexCount > std::numeric_limits<int32_t>::max() ||
      blocksX > std::numeric_limits<int32_t>::max())
    return -1;
  (void)hipGetLastError();
  hipLaunchKernelGGL(getRowsKernel<Block>,
                     dim3(static_cast<unsigned>(blocksX),
                          static_cast<unsigned>(indexCount)),
                     dim3(kThreads), 0, static_cast<hipStream_t>(stream),
                     static_cast<const Block *>(table), indices, output,
                     rowCount, width, errorFlag);
  return static_cast<int>(hipGetLastError());
}
#endif

} // namespace

#if defined(HIP_EP_DEVICE_ONLY)
#define HIPEP_DEFINE_KQUANT_GET_ROWS_NATIVE(NAME, name, id, values, bytes,     \
                                            alignment)                         \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_get_rows_##name(                                     \
          const void *__restrict__ table,                                      \
          const int32_t *__restrict__ indices, float *__restrict__ output,     \
          int64_t rowCount, int64_t width) {                                   \
    getRowsDevice<hip_kquant_##name##_block_t>(                                \
        static_cast<const hip_kquant_##name##_block_t *>(table), indices,      \
        output, rowCount, width, nullptr);                                     \
  }
HIP_KQUANT_FORMATS(HIPEP_DEFINE_KQUANT_GET_ROWS_NATIVE)
#undef HIPEP_DEFINE_KQUANT_GET_ROWS_NATIVE
#endif

#if !defined(HIP_EP_DEVICE_ONLY)
extern "C" int hip_kquant_get_rows(void *stream, const void *table,
                                   const int32_t *indices, float *output,
                                   int64_t index_count, int64_t row_count,
                                   int64_t width, int format_id,
                                   int *error_flag) {
  if (!table || !indices || !output || !error_flag) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_get_rows: null pointer\n");
    return -1;
  }
  if (index_count < 0 || row_count <= 0 || width <= 0) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_kquant_get_rows: invalid extents\n");
    return -1;
  }
  if (index_count == 0)
    return 0;
  switch (format_id) {
#define HIP_KQUANT_GET_ROWS_CASE(NAME, name, id, values, bytes, alignment)     \
  case id:                                                                     \
    if (width % values != 0)                                                   \
      break;                                                                   \
    return launch<hip_kquant_##name##_block_t>(stream, table, indices, output, \
                                               index_count, row_count, width,  \
                                               error_flag);
    HIP_KQUANT_FORMATS(HIP_KQUANT_GET_ROWS_CASE)
#undef HIP_KQUANT_GET_ROWS_CASE
  default:
    std::fprintf(stderr,
                 "[custom_kernels] hip_kquant_get_rows: unsupported "
                 "format_id=%d\n",
                 format_id);
    return -1;
  }
  std::fprintf(stderr,
               "[custom_kernels] hip_kquant_get_rows: width %lld is not whole "
               "blocks\n",
               static_cast<long long>(width));
  return -1;
}
#endif
