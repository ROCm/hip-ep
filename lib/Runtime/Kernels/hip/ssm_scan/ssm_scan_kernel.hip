/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * The fixed-width scan follows llama.cpp's ggml/src/ggml-cuda/ssm-scan.cu
 * (ssm_scan_f32_group). llama.cpp is Copyright (c) 2023-2026 The ggml authors
 * and is distributed under the MIT License.
 */

//===- ssm_scan_kernel.hip - GGML's selective state-space scan (Mamba-2) -===//
//
// GGML's SSM_SCAN with one decay per head: each sequence continues the state
// row its id names; per token the state is state * exp(dt * a) + B * x * dt
// (dt through softplus) and the output its dot with C. The outputs [B, T, H,
// D] come first in the packed result, the sequences' final states [B, H, D,
// S] after them.
//
//===----------------------------------------------------------------------===//

#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

// State channels each lane of a wave carries across tokens: a state row of up
// to this many times the wave size stays in registers for the whole scan.
constexpr int kChannelsPerLane = 8;
constexpr int kThreads = 128;

__device__ __forceinline__ float waveSum(float value) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1)
    value += __shfl_xor(value, offset, warpSize);
  return value;
}

__device__ __forceinline__ float softplus(float x) {
  return x <= 20.0F ? log1pf(expf(x)) : x;
}

/// Where x, B and C are read: a sequence's and a token's strides (elements),
/// the heads (groups) and their values dense within a token.
struct Strides {
  int64_t xSequence, xToken, bSequence, bToken, cSequence, cToken;
};

// One wave per (sequence, head, head-width row): the lanes split the state
// channels, `Channels` a lane (0: any width up to kChannelsPerLane a lane, with
// bounds checks), and the tokens are walked in order. `skip` (one value a
// head, or null) adds skip[h] * x to each output; `dtBias` (one value a head,
// or null) is added to dt. `finalStates` may be `states` only when every
// sequence continues its own row (ids[b] == b): a row's channels are read
// before they are written, but another sequence's row may already be written.
template <int Channels>
__global__ void __launch_bounds__(kThreads) ssmScanKernel(
    const float *states, const float *__restrict__ x,
    const float *__restrict__ dt, const float *__restrict__ a,
    const float *__restrict__ b, const float *__restrict__ c,
    const int32_t *__restrict__ ids, const float *__restrict__ skip,
    const float *__restrict__ dtBias, float *__restrict__ output, float *finalStates, Strides strides,
    int64_t stateRows, int64_t sequenceCount, int64_t tokenCount,
    int64_t headCount, int64_t headWidth, int64_t groupCount,
    int64_t stateWidth, int *deviceErrorFlag) {
  constexpr int kSlots = Channels > 0 ? Channels : kChannelsPerLane;
  const int lane = threadIdx.x % warpSize;
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * (blockDim.x / warpSize) +
      threadIdx.x / warpSize;
  if (row >= sequenceCount * headCount * headWidth)
    return;
  const int64_t column = row % headWidth;
  const int64_t head = (row / headWidth) % headCount;
  const int64_t sequence = row / (headWidth * headCount);
  const int64_t group = head / (headCount / groupCount);

  const int32_t id = ids[sequence];
  if (id < 0 || id >= stateRows) {
    if (lane == 0)
      atomicCAS(deviceErrorFlag, 0, -1);
    return;
  }
  const int64_t rowState = (head * headWidth + column) * stateWidth;
  const int64_t stateSize = headCount * headWidth * stateWidth;
  const float *initial = states + id * stateSize + rowState;
  float *finalState = finalStates + sequence * stateSize + rowState;

  float state[kSlots];
#pragma unroll
  for (int k = 0; k < kSlots; ++k) {
    const int64_t channel = lane + static_cast<int64_t>(k) * warpSize;
    state[k] = (Channels > 0 || channel < stateWidth) ? initial[channel] : 0.0F;
  }

  const float decay = a[head];
  const float skipped = skip ? skip[head] : 0.0F;
  const float bias = dtBias ? dtBias[head] : 0.0F;
  const float *xRow =
      x + sequence * strides.xSequence + head * headWidth + column;
  const float *dtRow = dt + sequence * tokenCount * headCount + head;
  const float *bRow = b + sequence * strides.bSequence + group * stateWidth;
  const float *cRow = c + sequence * strides.cSequence + group * stateWidth;
  float *outputs = output + (sequence * tokenCount * headCount + head) * headWidth +
                   column;
  for (int64_t token = 0; token < tokenCount; ++token) {
    const float step = softplus(dtRow[token * headCount] + bias);
    const float decayed = expf(step * decay);
    const float value = xRow[token * strides.xToken];
    const float input = value * step;
    const float *bToken = bRow + token * strides.bToken;
    const float *cToken = cRow + token * strides.cToken;
    float sum = 0.0F;
#pragma unroll
    for (int k = 0; k < kSlots; ++k) {
      const int64_t channel = lane + static_cast<int64_t>(k) * warpSize;
      if (Channels > 0 || channel < stateWidth) {
        state[k] = state[k] * decayed + bToken[channel] * input;
        sum += state[k] * cToken[channel];
      }
    }
    sum = waveSum(sum);
    if (lane == 0)
      outputs[token * headCount * headWidth] =
          skip ? sum + skipped * value : sum;
  }

#pragma unroll
  for (int k = 0; k < kSlots; ++k) {
    const int64_t channel = lane + static_cast<int64_t>(k) * warpSize;
    if (Channels > 0 || channel < stateWidth)
      finalState[channel] = state[k];
  }
}

// A wave a row spends most of a token on work every lane repeats (dt's
// softplus, the decay, the addresses) and on a five-step reduction for only
// the state's channels. Over several tokens, kLanesPerRow lanes a row instead
// share that work four ways and reduce in two steps: lane j of a row carries
// channels j + kLanesPerRow * k, `Quarter` of them. Same operands and aliasing
// rule as ssmScanKernel.
constexpr int kLanesPerRow = 4;

// The sum of v[Begin, Begin + Count), added pairwise.
template <int Begin, int Count> struct PairwiseSum {
  __device__ __forceinline__ static float of(const float *v) {
    return PairwiseSum<Begin, Count / 2>::of(v) +
           PairwiseSum<Begin + Count / 2, Count - Count / 2>::of(v);
  }
};
template <int Begin> struct PairwiseSum<Begin, 1> {
  __device__ __forceinline__ static float of(const float *v) {
    return v[Begin];
  }
};

template <int Quarter>
__global__ void __launch_bounds__(kThreads) ssmScanRowKernel(
    const float *states, const float *__restrict__ x,
    const float *__restrict__ dt, const float *__restrict__ a,
    const float *__restrict__ b, const float *__restrict__ c,
    const int32_t *__restrict__ ids, const float *__restrict__ skip,
    const float *__restrict__ dtBias, float *__restrict__ output,
    float *finalStates, Strides strides, int64_t stateRows,
    int64_t sequenceCount, int64_t tokenCount, int64_t headCount,
    int64_t headWidth, int64_t groupCount, int64_t stateWidth,
    int *deviceErrorFlag) {
  static_assert(Quarter % 4 == 0, "partial sums of four channels");
  const int lane = threadIdx.x % kLanesPerRow;
  // A row's lanes are adjacent, so they return together and every shuffle
  // below stays within a row.
  const int64_t row =
      static_cast<int64_t>(blockIdx.x) * (kThreads / kLanesPerRow) +
      threadIdx.x / kLanesPerRow;
  if (row >= sequenceCount * headCount * headWidth)
    return;
  const int64_t column = row % headWidth;
  const int64_t head = (row / headWidth) % headCount;
  const int64_t sequence = row / (headWidth * headCount);
  const int64_t group = head / (headCount / groupCount);

  const int32_t id = ids[sequence];
  if (id < 0 || id >= stateRows) {
    if (lane == 0)
      atomicCAS(deviceErrorFlag, 0, -1);
    return;
  }
  const int64_t rowState = (head * headWidth + column) * stateWidth + lane;
  const int64_t stateSize = headCount * headWidth * stateWidth;
  const float *initial = states + id * stateSize + rowState;
  float *finalState = finalStates + sequence * stateSize + rowState;

  float state[Quarter];
#pragma unroll
  for (int k = 0; k < Quarter; ++k)
    state[k] = initial[k * kLanesPerRow];

  const float decay = a[head];
  const float skipped = skip ? skip[head] : 0.0F;
  const float bias = dtBias ? dtBias[head] : 0.0F;
  const float *xRow =
      x + sequence * strides.xSequence + head * headWidth + column;
  const float *dtRow = dt + sequence * tokenCount * headCount + head;
  const float *bRow =
      b + sequence * strides.bSequence + group * stateWidth + lane;
  const float *cRow =
      c + sequence * strides.cSequence + group * stateWidth + lane;
  float *outputs =
      output + (sequence * tokenCount * headCount + head) * headWidth + column;
  for (int64_t token = 0; token < tokenCount; ++token) {
    const float step = softplus(dtRow[token * headCount] + bias);
    const float decayed = expf(step * decay);
    const float value = xRow[token * strides.xToken];
    const float input = value * step;
    const float *bToken = bRow + token * strides.bToken;
    const float *cToken = cRow + token * strides.cToken;
    // The token's B and C first, so their loads are all in flight together.
    float bv[Quarter], cv[Quarter];
#pragma unroll
    for (int k = 0; k < Quarter; ++k) {
      bv[k] = bToken[k * kLanesPerRow];
      cv[k] = cToken[k * kLanesPerRow];
    }
    // Four channels a partial sum, then pairwise: as deep as the wave
    // kernel's sum. One chain of `Quarter` terms a lane loses several times
    // the accuracy where the terms cancel.
    float partial[Quarter / 4];
#pragma unroll
    for (int p = 0; p < Quarter / 4; ++p) {
      float sum = 0.0F;
#pragma unroll
      for (int k = 4 * p; k < 4 * p + 4; ++k) {
        state[k] = state[k] * decayed + bv[k] * input;
        sum += state[k] * cv[k];
      }
      partial[p] = sum;
    }
    float sum = PairwiseSum<0, Quarter / 4>::of(partial);
    sum += __shfl_xor(sum, 2, kLanesPerRow);
    sum += __shfl_xor(sum, 1, kLanesPerRow);
    if (lane == 0)
      outputs[token * headCount * headWidth] =
          skip ? sum + skipped * value : sum;
  }

#pragma unroll
  for (int k = 0; k < Quarter; ++k)
    finalState[k * kLanesPerRow] = state[k];
}

bool checkedMultiply(int64_t lhs, int64_t rhs, int64_t &result) {
  if (lhs < 0 || rhs < 0 ||
      (rhs != 0 && lhs > std::numeric_limits<int64_t>::max() / rhs))
    return false;
  result = lhs * rhs;
  return true;
}

} // namespace

extern "C" int hip_ssm_scan_strided_f32(
    void *stream, const float *states, const float *x, const float *dt,
    const float *a, const float *b, const float *c, const int32_t *ids,
    const float *skip, const float *dt_bias, float *output,
    float *final_states, const int64_t *strides, int64_t state_rows, int64_t sequence_count,
    int64_t token_count, int64_t head_count, int64_t head_width,
    int64_t group_count, int64_t state_width, void *device_error_flag) {
  int64_t rows = 0;
  int64_t outputs = 0;
  if (!states || !x || !dt || !a || !b || !c || !ids || !output || !strides ||
      !device_error_flag || state_rows <= 0 || sequence_count < 0 ||
      token_count < 0 || head_width <= 0 || group_count <= 0 ||
      state_width <= 0 || head_count <= 0 || head_count % group_count != 0 ||
      !checkedMultiply(sequence_count, head_count, rows) ||
      !checkedMultiply(rows, head_width, rows) ||
      !checkedMultiply(rows, token_count, outputs)) {
    std::fprintf(stderr, "[custom_kernels] hip_ssm_scan_strided_f32: invalid argument\n");
    return -1;
  }
  if (rows == 0)
    return 0;
  int device = 0;
  int warp = 0;
  if (hipGetDevice(&device) != hipSuccess ||
      hipDeviceGetAttribute(&warp, hipDeviceAttributeWarpSize, device) !=
          hipSuccess ||
      warp <= 0) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_ssm_scan_strided_f32: cannot query the device\n");
    return -1;
  }
  if (state_width > static_cast<int64_t>(kChannelsPerLane) * warp) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_ssm_scan_strided_f32: state width %lld exceeds "
                 "%d a wave\n",
                 static_cast<long long>(state_width), kChannelsPerLane * warp);
    return -1;
  }
  // The wave kernel's grid is the larger of the two.
  const int64_t waveRows = kThreads / warp;
  const int64_t laneRows = kThreads / kLanesPerRow;
  if ((rows + waveRows - 1) / waveRows > std::numeric_limits<unsigned int>::max()) {
    std::fprintf(stderr, "[custom_kernels] hip_ssm_scan_strided_f32: grid overflow\n");
    return -1;
  }
  // The final states follow the outputs, unless they have a place of their
  // own.
  float *finalStates = final_states ? final_states : output + outputs;
  const Strides layout{strides[0], strides[1], strides[2],
                       strides[3], strides[4], strides[5]};
  const auto launch = [&](auto kernel, int64_t rowsPerBlock) {
    const int64_t blocks = (rows + rowsPerBlock - 1) / rowsPerBlock;
    (void)hipGetLastError();
    hipLaunchKernelGGL(kernel, dim3(static_cast<unsigned int>(blocks)),
                       dim3(kThreads), 0, static_cast<hipStream_t>(stream),
                       states, x, dt, a, b, c, ids, skip, dt_bias, output,
                       finalStates,
                       layout, state_rows, sequence_count, token_count,
                       head_count, head_width, group_count, state_width,
                       static_cast<int *>(device_error_flag));
    return hipGetLastError();
  };
  // One token (decode) is bound by the state's traffic on either kernel and
  // keeps the wave one.
  const bool lanes = token_count > 1;
  hipError_t error;
  if (lanes && state_width == 16 * kLanesPerRow)
    error = launch(ssmScanRowKernel<16>, laneRows);
  else if (lanes && state_width == 24 * kLanesPerRow)
    error = launch(ssmScanRowKernel<24>, laneRows);
  else if (lanes && state_width == 32 * kLanesPerRow)
    error = launch(ssmScanRowKernel<32>, laneRows);
  else if (lanes && state_width == 64 * kLanesPerRow)
    error = launch(ssmScanRowKernel<64>, laneRows);
  else if (state_width == 2 * warp)
    error = launch(ssmScanKernel<2>, waveRows);
  else if (state_width == 4 * warp)
    error = launch(ssmScanKernel<4>, waveRows);
  else if (state_width == 8 * warp)
    error = launch(ssmScanKernel<8>, waveRows);
  else
    error = launch(ssmScanKernel<0>, waveRows);
  if (error != hipSuccess) {
    std::fprintf(stderr, "[custom_kernels] hip_ssm_scan_strided_f32: launch failed (%s)\n",
                 hipGetErrorString(error));
    return static_cast<int>(error);
  }
  return 0;
}
