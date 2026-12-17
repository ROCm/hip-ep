/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip_custom_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>

namespace {

__device__ float load_act(__half v) { return __half2float(v); }
__device__ float load_act(float v) { return v; }
__device__ __half store_act(__half /*tag*/, float v) { return __float2half(v); }
__device__ float store_act(float /*tag*/, float v) { return v; }

template <typename T>
__global__ void varlen_causal_conv_kernel(
    const T *__restrict__ input, const T *__restrict__ weight,
    const int32_t *__restrict__ cumulative, const T *__restrict__ bias,
    const T *initial_state, T *__restrict__ output, T *present,
    int total_tokens, int channels, int batch, int kernel_size, int dilation,
    int state_len, int activation) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int b = blockIdx.y;
  if (c >= channels || b >= batch)
    return;
  if (cumulative[0] != 0 || cumulative[batch] != total_tokens)
    return;

  int start = cumulative[b];
  int end = cumulative[b + 1];
  if (start < 0 || end < start || end > total_tokens)
    return;

  const T *past =
      initial_state + (static_cast<int64_t>(b) * channels + c) * state_len;
  const T *taps = weight + static_cast<int64_t>(c) * kernel_size;
  float bias_v = bias ? load_act(bias[c]) : 0.f;
  int seq = end - start;

  // Local position p >= 0 is the request's input token p; p < 0 reaches into
  // the carried state, where past[state_len + p] is the sample p tokens back.
  auto sample_at = [&](int p) -> float {
    if (p >= 0)
      return load_act(input[(static_cast<int64_t>(start + p) * channels) + c]);
    return load_act(past[state_len + p]);
  };

  for (int t = 0; t < seq; ++t) {
    float acc = bias_v;
    for (int j = 0; j < kernel_size; ++j)
      acc += sample_at(t - (kernel_size - 1 - j) * dilation) *
             load_act(taps[j]);
    if (activation)
      acc = acc / (1.f + expf(-acc));
    output[(static_cast<int64_t>(start + t) * channels) + c] =
        store_act(T{}, acc);
  }

  // The new state is the last state_len samples of that sequence. Entry i only
  // reads past[seq + i], which is beyond every entry written so far, so
  // initial_state and final_state may be the same buffer.
  T *next = present + (static_cast<int64_t>(b) * channels + c) * state_len;
  for (int i = 0; i < state_len; ++i)
    next[i] = store_act(T{}, sample_at(seq - state_len + i));
}

// Token-tiled form of the same kernel. The serial kernel above runs one thread
// per channel through the whole request, so a long prefill has only
// channels/256 blocks and is latency-bound. Here grid.y adds token tiles of
// kTokTile; each thread computes kTokTile outputs of one channel. Only tile 0
// can reach the carried state (the tap window (kernel_size-1)*dilation must
// fit in one tile, which the launcher checks), and tile 0 alone writes the new
// state after its outputs, so initial_state may still alias final_state: every
// read of the old state happens in the same thread, before its writes, exactly
// as in the serial kernel.
constexpr int kTokTile = 16;

template <typename T>
__global__ void varlen_causal_conv_tiled_kernel(
    const T *__restrict__ input, const T *__restrict__ weight,
    const int32_t *__restrict__ cumulative, const T *__restrict__ bias,
    const T *initial_state, T *__restrict__ output, T *present,
    int total_tokens, int channels, int batch, int kernel_size, int dilation,
    int state_len, int activation) {
  int c = blockIdx.x * blockDim.x + threadIdx.x;
  int tile = blockIdx.y;
  int b = blockIdx.z;
  if (c >= channels || b >= batch)
    return;
  if (cumulative[0] != 0 || cumulative[batch] != total_tokens)
    return;

  int start = cumulative[b];
  int end = cumulative[b + 1];
  if (start < 0 || end < start || end > total_tokens)
    return;
  int seq = end - start;
  int t0 = tile * kTokTile;
  if (t0 >= seq && tile != 0)
    return;

  const T *past =
      initial_state + (static_cast<int64_t>(b) * channels + c) * state_len;
  const T *taps = weight + static_cast<int64_t>(c) * kernel_size;
  float bias_v = bias ? load_act(bias[c]) : 0.f;
  auto sample_at = [&](int p) -> float {
    if (p >= 0)
      return load_act(input[(static_cast<int64_t>(start + p) * channels) + c]);
    return load_act(past[state_len + p]);
  };

  int t1 = min(seq, t0 + kTokTile);
  for (int t = t0; t < t1; ++t) {
    float acc = bias_v;
    for (int j = 0; j < kernel_size; ++j)
      acc += sample_at(t - (kernel_size - 1 - j) * dilation) *
             load_act(taps[j]);
    if (activation)
      acc = acc / (1.f + expf(-acc));
    output[(static_cast<int64_t>(start + t) * channels) + c] =
        store_act(T{}, acc);
  }

  if (tile == 0) {
    T *next = present + (static_cast<int64_t>(b) * channels + c) * state_len;
    for (int i = 0; i < state_len; ++i)
      next[i] = store_act(T{}, sample_at(seq - state_len + i));
  }
}

template <typename T>
int launch_varlen(hipStream_t stream, const void *input, const void *weight,
                  const void *cumulative, const void *bias,
                  const void *initial_state, void *output, void *present,
                  int total_tokens, int channels, int batch, int kernel_size,
                  int dilation, int state_len, int activation) {
  constexpr int kThreads = 256;
  int blocks = (channels + kThreads - 1) / kThreads;
  (void)hipGetLastError();
  // Requests' lengths live on the device; the mean length decides whether
  // token tiles pay off, and a tap window wider than a tile keeps the serial
  // kernel (only tile 0 may touch the carried state).
  const int64_t window = static_cast<int64_t>(kernel_size - 1) * dilation;
  if (total_tokens >= 2 * kTokTile * batch && window <= kTokTile &&
      state_len <= kTokTile) {
    const int tiles = (total_tokens + kTokTile - 1) / kTokTile;
    hipLaunchKernelGGL(varlen_causal_conv_tiled_kernel<T>,
                       dim3(blocks, tiles, batch), dim3(kThreads), 0, stream,
                       static_cast<const T *>(input),
                       static_cast<const T *>(weight),
                       static_cast<const int32_t *>(cumulative),
                       static_cast<const T *>(bias),
                       static_cast<const T *>(initial_state),
                       static_cast<T *>(output), static_cast<T *>(present),
                       total_tokens, channels, batch, kernel_size, dilation,
                       state_len, activation);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr,
              "[custom_kernels] hip_varlen_causal_conv launch failed: %s\n",
              hipGetErrorString(err));
      return static_cast<int>(err);
    }
    return 0;
  }
  hipLaunchKernelGGL(varlen_causal_conv_kernel<T>, dim3(blocks, batch),
                     dim3(kThreads), 0, stream, static_cast<const T *>(input),
                     static_cast<const T *>(weight),
                     static_cast<const int32_t *>(cumulative),
                     static_cast<const T *>(bias),
                     static_cast<const T *>(initial_state),
                     static_cast<T *>(output), static_cast<T *>(present),
                     total_tokens, channels, batch, kernel_size, dilation,
                     state_len, activation);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_varlen_causal_conv launch failed: %s\n",
            hipGetErrorString(err));
    return static_cast<int>(err);
  }
  return 0;
}

bool fits_int(int64_t value) {
  return value >= 0 && value <= static_cast<int64_t>(INT32_MAX);
}

} // namespace

extern "C" int hip_varlen_causal_conv(
    void *stream_ptr, const void *input, const void *weight,
    const void *cumulative_sequence_length, const void *bias,
    const void *initial_state, void *output, void *final_state,
    int64_t total_tokens, int64_t channels, int64_t batch, int64_t kernel_size,
    int64_t dilation, int64_t state_len, int64_t activation,
    int64_t element_size_bytes) {
  if (!fits_int(total_tokens) || !fits_int(channels) || !fits_int(batch) ||
      !fits_int(kernel_size) || !fits_int(dilation) || !fits_int(state_len))
    return -1;
  auto stream = static_cast<hipStream_t>(stream_ptr);
  if (element_size_bytes == 2) {
    return launch_varlen<__half>(
        stream, input, weight, cumulative_sequence_length, bias, initial_state,
        output, final_state, static_cast<int>(total_tokens),
        static_cast<int>(channels), static_cast<int>(batch),
        static_cast<int>(kernel_size), static_cast<int>(dilation),
        static_cast<int>(state_len), static_cast<int>(activation));
  }
  if (element_size_bytes == 4) {
    return launch_varlen<float>(
        stream, input, weight, cumulative_sequence_length, bias, initial_state,
        output, final_state, static_cast<int>(total_tokens),
        static_cast<int>(channels), static_cast<int>(batch),
        static_cast<int>(kernel_size), static_cast<int>(dilation),
        static_cast<int>(state_len), static_cast<int>(activation));
  }
  return -1;
}
