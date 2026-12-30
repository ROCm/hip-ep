/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GGML's SSM_CONV of one sequence, its K - 1 carried columns read from and
// written back to the cache: a thread a channel and a run of tokens, the
// window in registers. The cache is the K - 1 columns a channel, or rows of
// all channels (token-major) the carried columns are at, written over from
// its first row with the carried columns and the step's.

#include "hip_custom_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

constexpr int kThreads = 256;
// The tokens a thread convolves: its window starts K - 1 tokens back, read
// again by the thread before it.
constexpr int kConvTokens = 16;

/// Column `t` of channel c's sequence: the state's for t < 0 (its K - 1
/// columns oldest first: a channel's own, or the rows `window` names), else
/// token t's.
template <int K>
__device__ inline float convColumn(const float *x, const float *state,
                                   const int32_t *window, int64_t channels,
                                   int64_t c, int64_t t) {
  if (t >= 0)
    return x[t * channels + c];
  if (window)
    return state[window[(K - 1) + t] * channels + c];
  return state[c * (K - 1) + (K - 1) + t];
}

template <int K>
__global__ void ssmConvGgmlCacheKernel(const float *__restrict__ x,
                                       const float *__restrict__ weights,
                                       const float *state, float *output,
                                       float *newState, int64_t tokens,
                                       int64_t channels, int silu,
                                       const float *__restrict__ bias,
                                       const int32_t *__restrict__ window) {
  static_assert(kConvTokens >= K - 1, "only the first run reads the state");
  const int64_t c = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= channels)
    return;
  const int64_t t0 = static_cast<int64_t>(blockIdx.y) * kConvTokens;
  float w[K];
#pragma unroll
  for (int k = 0; k < K; ++k)
    w[k] = weights[c * K + k];
  // The window: the last K - 1 columns seen, oldest first.
  const float shift = bias ? bias[c] : 0.0f;
  float recent[K - 1];
#pragma unroll
  for (int j = 0; j < K - 1; ++j)
    recent[j] = convColumn<K>(x, state, window, channels, c, t0 - (K - 1) + j);
  // The first run's thread alone reads the state: it writes the new one, so
  // the state may be updated in place.
  if (blockIdx.y == 0) {
    if (window) {
      // The carried columns, then the step's, from the first row on.
#pragma unroll
      for (int j = 0; j < K - 1; ++j)
        newState[j * channels + c] = recent[j];
      for (int64_t t = 0; t < tokens; ++t)
        newState[(K - 1 + t) * channels + c] = x[t * channels + c];
    } else {
      float last[K - 1];
#pragma unroll
      for (int j = 0; j < K - 1; ++j)
        last[j] = convColumn<K>(x, state, nullptr, channels, c,
                                tokens - (K - 1) + j);
#pragma unroll
      for (int j = 0; j < K - 1; ++j)
        newState[c * (K - 1) + j] = last[j];
    }
  }
#pragma unroll
  for (int i = 0; i < kConvTokens; ++i) {
    const int64_t t = t0 + i;
    if (t >= tokens)
      break;
    const float current = x[t * channels + c];
    // GGML's order: the taps from the oldest column.
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < K - 1; ++k)
      sum += recent[k] * w[k];
    sum += current * w[K - 1];
    sum += shift;
    if (silu)
      sum = sum * (1.0f / (1.0f + expf(-sum)));
    output[t * channels + c] = sum;
#pragma unroll
    for (int j = 0; j < K - 2; ++j)
      recent[j] = recent[j + 1];
    recent[K - 2] = current;
  }
}

} // namespace

extern "C" int hip_ssm_conv_ggml_cache_f32(
    void *stream, const float *x, const float *weights, const float *state,
    float *output, float *new_state, int64_t tokens, int64_t channels,
    int64_t kernel, int activation, const float *bias, const int32_t *window,
    int64_t state_rows) {
  if (!x || !weights || !state || !output || !new_state || tokens < 0 ||
      channels <= 0 || (activation != 0 && activation != 1) ||
      (window && kernel - 1 + tokens > state_rows)) {
    std::fprintf(stderr, "[custom_kernels] hip_ssm_conv_ggml_cache_f32: "
                         "invalid arguments\n");
    return -1;
  }
  // A step without tokens still writes the state.
  const int64_t runs = tokens == 0 ? 1 : (tokens + kConvTokens - 1) / kConvTokens;
  if (runs > 65535) {
    std::fprintf(stderr, "[custom_kernels] hip_ssm_conv_ggml_cache_f32: "
                         "%lld tokens\n",
                 static_cast<long long>(tokens));
    return -1;
  }
  const dim3 grid(static_cast<unsigned>((channels + kThreads - 1) / kThreads),
                  static_cast<unsigned>(runs));
  hipStream_t s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  switch (kernel) {
  case 2:
    hipLaunchKernelGGL(ssmConvGgmlCacheKernel<2>, grid, dim3(kThreads), 0, s,
                       x, weights, state, output, new_state, tokens, channels,
                       activation, bias, window);
    break;
  case 3:
    hipLaunchKernelGGL(ssmConvGgmlCacheKernel<3>, grid, dim3(kThreads), 0, s,
                       x, weights, state, output, new_state, tokens, channels,
                       activation, bias, window);
    break;
  case 4:
    hipLaunchKernelGGL(ssmConvGgmlCacheKernel<4>, grid, dim3(kThreads), 0, s,
                       x, weights, state, output, new_state, tokens, channels,
                       activation, bias, window);
    break;
  default:
    std::fprintf(stderr,
                 "[custom_kernels] hip_ssm_conv_ggml_cache_f32: kernel %lld "
                 "not supported\n",
                 static_cast<long long>(kernel));
    return -1;
  }
  return static_cast<int>(hipGetLastError());
}
