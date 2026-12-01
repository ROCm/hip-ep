/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// A mixture of experts' routing in one kernel. Ported from llama.cpp's
// ggml/src/ggml-cuda/topk-moe.cu at commit
// 1623d8ce47bc0bee9757068780c23ca7abd45160. llama.cpp is Copyright (c)
// 2023-2026 The ggml authors and is distributed under the MIT License; see
// lib/Runtime/Kernels/licenses/llama.cpp/LICENSE.

#include "hip/moe_route_abi.h"
#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

// Expert counts up to kMaximumExperts sit in registers, kMaximumExperts / 32
// per lane; a row may select at most kMaximumSelected of them.
constexpr int kMaximumExperts = HIP_MOE_ROUTE_MAX_EXPERTS;
constexpr int kMaximumSelected = HIP_MOE_ROUTE_MAX_SELECTED;
constexpr int kLanes = 32;
constexpr int kRowsPerBlock = 8;

struct RouteConfig {
  bool softmaxGate;    // softmax over the experts first, else the logits
  bool normalize;      // divide the selected weights by max(sum, floor)
  bool delayedSoftmax; // softmax over the selected weights instead
  float floor;
  float scale;
  bool additiveFloor; // by sum + floor instead
};

__device__ float laneMax(float value) {
#pragma unroll
  for (int offset = kLanes / 2; offset > 0; offset >>= 1)
    value = fmaxf(value, __shfl_xor(value, offset, kLanes));
  return value;
}

__device__ float laneSum(float value) {
#pragma unroll
  for (int offset = kLanes / 2; offset > 0; offset >>= 1)
    value += __shfl_xor(value, offset, kLanes);
  return value;
}

// Softmax over the values a 32-lane group holds, lane + 32 * i for slot i;
// slots at or past `limit` read as absent.
template <int slots>
__device__ void softmaxInPlace(float (&values)[slots], int limit, int lane) {
  float maximum = -INFINITY;
#pragma unroll
  for (int i = 0; i < slots; ++i)
    if (lane + i * kLanes < limit)
      maximum = fmaxf(maximum, values[i]);
  maximum = laneMax(maximum);
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < slots; ++i) {
    if (lane + i * kLanes < limit) {
      values[i] = expf(values[i] - maximum);
      sum += values[i];
    } else {
      values[i] = 0.0f;
    }
  }
  const float inverse = 1.0f / laneSum(sum);
#pragma unroll
  for (int i = 0; i < slots; ++i)
    if (lane + i * kLanes < limit)
      values[i] *= inverse;
}

// One token per 32-lane group: gate the router logits (softmax or none), pick
// the selectedCount largest by repeated arg-max with ties to the lower expert,
// then normalize the picked weights, or take a softmax over them, and scale.
// Expert ids and weights are written compactly per row.
template <int slots>
__global__ void __launch_bounds__(kRowsPerBlock *kLanes)
    moeRouteKernel(const float *__restrict__ logits, float *__restrict__ weights,
                   int32_t *__restrict__ expertIds, int rowCount,
                   int expertCount, int selectedCount, RouteConfig config) {
  const int row = blockIdx.x * kRowsPerBlock + threadIdx.y;
  if (row >= rowCount)
    return;
  const int lane = threadIdx.x;
  logits += static_cast<int64_t>(row) * expertCount;
  weights += static_cast<int64_t>(row) * selectedCount;
  expertIds += static_cast<int64_t>(row) * selectedCount;

  float gate[slots];
#pragma unroll
  for (int i = 0; i < slots; ++i) {
    const int expert = lane + i * kLanes;
    gate[i] = expert < expertCount ? logits[expert] : -INFINITY;
  }
  if (config.softmaxGate && !config.delayedSoftmax)
    softmaxInPlace<slots>(gate, expertCount, lane);
  // A NaN never wins a comparison, so it would be picked repeatedly;
  // -FLT_MAX still loses to everything finite and is unique per pick.
#pragma unroll
  for (int i = 0; i < slots; ++i)
    if (isnan(gate[i]))
      gate[i] = -FLT_MAX;

  float picked[slots];
#pragma unroll
  for (int i = 0; i < slots; ++i)
    picked[i] = 0.0f;
  float pickedSum = 0.0f;
  for (int k = 0; k < selectedCount; ++k) {
    float bestValue = gate[0];
    int bestExpert = lane;
#pragma unroll
    for (int i = 1; i < slots; ++i) {
      const int expert = lane + i * kLanes;
      if (expert < expertCount && gate[i] > bestValue) {
        bestValue = gate[i];
        bestExpert = expert;
      }
    }
#pragma unroll
    for (int offset = kLanes / 2; offset > 0; offset >>= 1) {
      const float otherValue = __shfl_xor(bestValue, offset, kLanes);
      const int otherExpert = __shfl_xor(bestExpert, offset, kLanes);
      if (otherValue > bestValue ||
          (otherValue == bestValue && otherExpert < bestExpert)) {
        bestValue = otherValue;
        bestExpert = otherExpert;
      }
    }
    if ((bestExpert & (kLanes - 1)) == lane) {
      gate[bestExpert / kLanes] = -INFINITY;
      expertIds[k] = bestExpert;
      if (config.normalize)
        pickedSum += bestValue;
    }
    if ((k & (kLanes - 1)) == lane)
      picked[k / kLanes] = bestValue;
  }
  if (config.normalize) {
    const float sum = laneSum(pickedSum);
    const float inverse =
        1.0f / (config.additiveFloor ? sum + config.floor
                                     : fmaxf(sum, config.floor));
#pragma unroll
    for (int i = 0; i < slots; ++i)
      picked[i] *= inverse;
  }
  if (config.delayedSoftmax)
    softmaxInPlace<slots>(picked, selectedCount, lane);
#pragma unroll
  for (int i = 0; i < slots; ++i) {
    const int index = lane + i * kLanes;
    if (index < selectedCount)
      weights[index] = picked[i] * config.scale;
  }
}

hipError_t launchRoute(hipStream_t stream, const float *logits, float *weights,
                       int32_t *expertIds, int64_t rowCount,
                       int64_t expertCount, int64_t selectedCount,
                       const RouteConfig &config) {
  const dim3 grid(
      static_cast<unsigned>((rowCount + kRowsPerBlock - 1) / kRowsPerBlock));
  const dim3 block(kLanes, kRowsPerBlock);
  const int rows = static_cast<int>(rowCount);
  const int experts = static_cast<int>(expertCount);
  const int selected = static_cast<int>(selectedCount);
  const int64_t slots = (expertCount + kLanes - 1) / kLanes;
  // The smallest instantiation with room for every expert.
#define LAUNCH(SLOTS)                                                          \
  hipLaunchKernelGGL((moeRouteKernel<SLOTS>), grid, block, 0, stream, logits,  \
                     weights, expertIds, rows, experts, selected, config)
  if (slots <= 1)
    LAUNCH(1);
  else if (slots <= 2)
    LAUNCH(2);
  else if (slots <= 4)
    LAUNCH(4);
  else if (slots <= 8)
    LAUNCH(8);
  else if (slots <= 9)
    LAUNCH(9);
  else if (slots <= 16)
    LAUNCH(16);
  else
    LAUNCH(18);
#undef LAUNCH
  return hipGetLastError();
}

bool validElementCounts(int64_t rowCount, int64_t expertCount,
                        int64_t selectedCount) {
  if (rowCount < 0 || expertCount <= 0 || expertCount > kMaximumExperts ||
      selectedCount <= 0 || selectedCount > kMaximumSelected ||
      selectedCount > expertCount ||
      rowCount > std::numeric_limits<int>::max())
    return false;
  if (rowCount == 0)
    return true;
  const auto maximum = std::numeric_limits<int64_t>::max();
  return rowCount <= maximum / expertCount && rowCount <= maximum / selectedCount;
}

} // namespace

static_assert(kMaximumExperts <= kLanes * 18,
              "the largest instantiation holds every expert");

extern "C" int hip_moe_route(void *stream, const float *logits, float *weights,
                             int32_t *expert_ids, int64_t row_count,
                             int64_t expert_count, int64_t selected_count,
                             int gate, float denominator_floor,
                             int delayed_softmax, float scale,
                             int additive_floor) {
  const bool validGate =
      gate == HIP_MOE_ROUTE_GATE_SOFTMAX || gate == HIP_MOE_ROUTE_GATE_NONE;
  if (!validElementCounts(row_count, expert_count, selected_count) ||
      !validGate || !std::isfinite(denominator_floor) ||
      denominator_floor < 0.0F || !std::isfinite(scale) ||
      (delayed_softmax &&
       (gate != HIP_MOE_ROUTE_GATE_NONE || denominator_floor > 0.0F))) {
    std::fprintf(stderr, "[custom_kernels] hip_moe_route: invalid or "
                         "overflowing dimensions, gate, floor, or scale\n");
    return static_cast<int>(hipErrorInvalidValue);
  }
  if (row_count == 0)
    return static_cast<int>(hipSuccess);
  if (!logits || !weights || !expert_ids) {
    std::fprintf(stderr, "[custom_kernels] hip_moe_route: null tensor\n");
    return static_cast<int>(hipErrorInvalidValue);
  }
  const RouteConfig config{gate == HIP_MOE_ROUTE_GATE_SOFTMAX,
                           /*normalize=*/denominator_floor > 0.0F,
                           delayed_softmax != 0,
                           denominator_floor,
                           scale,
                           additive_floor != 0};
  (void)hipGetLastError();
  const hipError_t status =
      launchRoute(static_cast<hipStream_t>(stream), logits, weights, expert_ids,
                  row_count, expert_count, selected_count, config);
  if (status != hipSuccess)
    std::fprintf(stderr, "[custom_kernels] hip_moe_route launch failed: %s\n",
                 hipGetErrorString(status));
  return static_cast<int>(status);
}
