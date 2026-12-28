/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Hyper-connection pre-mix and post-mix-norm (hyper_connection_kernel.hip's
 * F32 kernels, the same arithmetic) that also write the value a packed
 * projection reads next as Q8_1 blocks, as hip_quantize_q8_1 writes them:
 * one call where llama.cpp's graph makes two.
 */

#include "hip_custom_kernels.h"
#include "hip/kquant_abi.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

using Q8_1Block = hip_q8_1_block_t;

// Element k of a row quantized in Q8_1 blocks (hip_quantize_q8_1's rounding):
// the 32 lanes of an aligned lane group call this together for the 32
// elements of one block, lane l holding element 32 * (k / 32) + l.
// `sum_integer` keeps a one-row activation's exact integer sum of the quants
// (hip/kquant_abi.h), else d * sum as F16.
__device__ inline void q8_1Store(float value, int64_t k, Q8_1Block *quantized,
                                 int sumInteger) {
  float maximum = fabsf(value);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 32));
  const float scale = maximum / 127.0f;
  int quant = scale == 0.0f ? 0 : static_cast<int>(roundf(value / scale));
  quant = quant < -127 ? -127 : (quant > 127 ? 127 : quant);
  int sum = quant;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    sum += __shfl_xor(sum, offset, 32);
  Q8_1Block &block = quantized[k >> 5];
  block.qs[k & 31] = static_cast<int8_t>(quant);
  if ((k & 31) == 0) {
    const __half_raw d = static_cast<__half_raw>(__float2half_rn(scale));
    block.d = d.x;
    if (sumInteger) {
      const int16_t signedSum = static_cast<int16_t>(sum);
      memcpy(&block.s, &signedSum, sizeof(signedSum));
    } else {
      const __half_raw s = static_cast<__half_raw>(
          __float2half_rn(scale * static_cast<float>(sum)));
      block.s = s.x;
    }
  }
}

__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }

// hyper_connection_kernel.hip's hc_gate for F32.
__device__ inline float postGate(float raw, int gateActivation) {
  if (!gateActivation)
    return raw;
  return sigmoid(raw / 4.f) * 2.f;
}

// hip_hc_pre_mix_kernel<float>, thread i owning element i (32 aligned lanes
// one block).
__global__ void preMixQ8_1Kernel(const float *__restrict__ streams,
                                 const float *__restrict__ gate,
                                 float *__restrict__ output,
                                 Q8_1Block *__restrict__ quantized,
                                 int64_t rows, int64_t branches, int64_t hidden,
                                 int featureGate, int gateSigmoid,
                                 float reductionScale, int sumInteger) {
  const int64_t n = rows * hidden;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  const int64_t row = i / hidden;
  const int64_t h = i - row * hidden;
  float sum = 0.f;
  for (int64_t c = 0; c < branches; ++c) {
    const int64_t xIndex = (row * branches + c) * hidden + h;
    const int64_t gIndex = featureGate ? xIndex : row * branches + c;
    float g = gate[gIndex];
    if (gateSigmoid)
      g = sigmoid(g);
    sum += streams[xIndex] * g;
  }
  output[i] = sum * reductionScale;
  q8_1Store(sum * reductionScale, i, quantized, sumInteger);
}

// hip_hc_post_mix_norm_wide_kernel<float, IT>: a 1024-thread block per
// (row, branch), thread t owning h = t + 1024 j.
constexpr int kWideThreads = 1024;
constexpr int64_t kWideMaxBlocks = 64;

template <int IT>
__global__ void __launch_bounds__(kWideThreads) postMixNormWideQ8_1Kernel(
    const float *__restrict__ streams, const float *__restrict__ blockOutput,
    const float *__restrict__ gate, const float *__restrict__ streamMix,
    const float *__restrict__ scale, float *__restrict__ residual,
    float *__restrict__ normed, Q8_1Block *__restrict__ quantized,
    int64_t rows, int64_t branches, int64_t hidden, int featureGate,
    int gateActivation, float epsilon, int sumInteger) {
  constexpr int NT = kWideThreads;
  const int64_t branchRow = static_cast<int64_t>(blockIdx.x);
  const int64_t row = branchRow / branches;
  const int64_t c = branchRow - row * branches;
  float branchGate = 0.f;
  if (!featureGate)
    branchGate = postGate(gate[row * branches + c], gateActivation);

  const float *blockRow = blockOutput + row * hidden;
  const float *scaleRow = scale + c * hidden;
  float *residualRow = residual + branchRow * hidden;
  float *normedRow = normed + branchRow * hidden;

  float y[IT], sc[IT];
  float sumsq = 0.f;
#pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int64_t h = threadIdx.x + int64_t(NT) * j;
    y[j] = 0.f;
    sc[j] = 0.f;
    if (h < hidden) {
      sc[j] = scaleRow[h];
      float base = 0.f;
      if (streamMix == nullptr) {
        base = streams[branchRow * hidden + h];
      } else {
        for (int64_t source = 0; source < branches; ++source) {
          int64_t mixIndex = (row * branches + source) * branches + c;
          int64_t xIndex = (row * branches + source) * hidden + h;
          base += streamMix[mixIndex] * streams[xIndex];
        }
      }
      float g = branchGate;
      if (featureGate)
        g = postGate(gate[branchRow * hidden + h], gateActivation);
      y[j] = base + g * blockRow[h];
      residualRow[h] = y[j];
      sumsq += y[j] * y[j];
    }
  }
  for (int off = warpSize / 2; off > 0; off >>= 1)
    sumsq += __shfl_xor(sumsq, off);
  __shared__ float partial[NT / 32];
  __shared__ float invRmsShared;
  const int lane = threadIdx.x % warpSize;
  const int wave = threadIdx.x / warpSize;
  const int waves = NT / warpSize;
  if (lane == 0)
    partial[wave] = sumsq;
  __syncthreads();
  if (wave == 0) {
    float v = lane < waves ? partial[lane] : 0.f;
    for (int off = warpSize / 2; off > 0; off >>= 1)
      v += __shfl_xor(v, off);
    if (lane == 0)
      invRmsShared = rsqrtf(v / static_cast<float>(hidden) + epsilon);
  }
  __syncthreads();
  const float invRms = invRmsShared;
#pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int64_t h = threadIdx.x + int64_t(NT) * j;
    if (h < hidden) {
      const float v = y[j] * invRms * sc[j];
      normedRow[h] = v;
      q8_1Store(v, branchRow * hidden + h, quantized, sumInteger);
    }
  }
}

// hip_hc_post_mix_norm_kernel<float>: a 256-thread block per (row, branch).
__global__ void postMixNormQ8_1Kernel(
    const float *__restrict__ streams, const float *__restrict__ blockOutput,
    const float *__restrict__ gate, const float *__restrict__ streamMix,
    const float *__restrict__ scale, float *__restrict__ residual,
    float *__restrict__ normed, Q8_1Block *__restrict__ quantized,
    int64_t rows, int64_t branches, int64_t hidden, int featureGate,
    int gateActivation, float epsilon, int sumInteger) {
  const int64_t branchRow = static_cast<int64_t>(blockIdx.x);
  if (branchRow >= rows * branches)
    return;
  const int64_t row = branchRow / branches;
  const int64_t c = branchRow - row * branches;
  float branchGate = 0.f;
  if (!featureGate)
    branchGate = postGate(gate[row * branches + c], gateActivation);

  const float *blockRow = blockOutput + row * hidden;
  const float *scaleRow = scale + c * hidden;
  float *residualRow = residual + branchRow * hidden;
  float *normedRow = normed + branchRow * hidden;

  __shared__ float reduce[256];
  __shared__ float invRmsShared;
  float localSumsq = 0.f;
  for (int64_t h = threadIdx.x; h < hidden; h += blockDim.x) {
    float base = 0.f;
    if (streamMix == nullptr) {
      base = streams[branchRow * hidden + h];
    } else {
      for (int64_t source = 0; source < branches; ++source) {
        int64_t mixIndex = (row * branches + source) * branches + c;
        int64_t xIndex = (row * branches + source) * hidden + h;
        base += streamMix[mixIndex] * streams[xIndex];
      }
    }
    float g = branchGate;
    if (featureGate)
      g = postGate(gate[branchRow * hidden + h], gateActivation);
    const float y = base + g * blockRow[h];
    residualRow[h] = y;
    localSumsq += y * y;
  }
  reduce[threadIdx.x] = localSumsq;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] += reduce[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0)
    invRmsShared = rsqrtf(reduce[0] / static_cast<float>(hidden) + epsilon);
  __syncthreads();
  const float invRms = invRmsShared;
  for (int64_t h = threadIdx.x; h < hidden; h += blockDim.x) {
    const float v = residualRow[h] * invRms * scaleRow[h];
    normedRow[h] = v;
    q8_1Store(v, branchRow * hidden + h, quantized, sumInteger);
  }
}

int finish(const char *name) {
  const hipError_t error = hipGetLastError();
  if (error != hipSuccess)
    fprintf(stderr, "[custom_kernels] %s launch failed: %s\n", name,
            hipGetErrorString(error));
  return static_cast<int>(error);
}

} // namespace

extern "C" int hip_hyper_connection_pre_mix_q8_1(
    void *stream, const float *streams, const float *pre_mix, float *output,
    void *quantized, int64_t rows, int64_t branches, int64_t hidden,
    int feature_gate, int gate_sigmoid, float reduction_scale,
    int sum_integer) {
  if (!streams || !pre_mix || !output || !quantized || rows < 0 ||
      branches <= 0 || hidden <= 0 || hidden % 32 != 0 ||
      rows * hidden / 256 >= 0x7fffffff ||
      reinterpret_cast<uintptr_t>(quantized) % alignof(Q8_1Block) != 0)
    return -1;
  if (rows == 0)
    return 0;
  constexpr int threads = 256;
  const int64_t blocks = (rows * hidden + threads - 1) / threads;
  (void)hipGetLastError();
  hipLaunchKernelGGL(preMixQ8_1Kernel, dim3(static_cast<unsigned>(blocks)),
                     dim3(threads), 0, static_cast<hipStream_t>(stream),
                     streams, pre_mix, output,
                     static_cast<Q8_1Block *>(quantized), rows, branches,
                     hidden, feature_gate, gate_sigmoid, reduction_scale,
                     sum_integer);
  return finish("hip_hyper_connection_pre_mix_q8_1");
}

extern "C" int hip_hyper_connection_post_mix_norm_q8_1(
    void *stream, const float *streams, const float *block_output,
    const float *gate, const float *stream_mix, const float *scale,
    float *residual, float *normed, void *quantized, int64_t rows,
    int64_t branches, int64_t hidden, int feature_gate, int gate_activation,
    float epsilon, int sum_integer) {
  if (!streams || !block_output || !gate || !scale || !residual || !normed ||
      !quantized || rows < 0 || branches <= 0 || hidden <= 0 ||
      hidden % 32 != 0 || rows * branches > 0x7fffffff ||
      reinterpret_cast<uintptr_t>(quantized) % alignof(Q8_1Block) != 0)
    return -1;
  const int64_t blocks = rows * branches;
  if (blocks == 0)
    return 0;
  hipStream_t s = static_cast<hipStream_t>(stream);
  auto *q = static_cast<Q8_1Block *>(quantized);
  (void)hipGetLastError();
  const auto wide = [&](auto kernel) {
    hipLaunchKernelGGL(kernel, dim3(static_cast<unsigned>(blocks)),
                       dim3(kWideThreads), 0, s, streams, block_output, gate,
                       stream_mix, scale, residual, normed, q, rows, branches,
                       hidden, feature_gate, gate_activation, epsilon,
                       sum_integer);
    return finish("hip_hyper_connection_post_mix_norm_q8_1");
  };
  if (blocks <= kWideMaxBlocks) {
    if (hidden <= kWideThreads)
      return wide(postMixNormWideQ8_1Kernel<1>);
    if (hidden <= 2 * kWideThreads)
      return wide(postMixNormWideQ8_1Kernel<2>);
    if (hidden <= 3 * kWideThreads)
      return wide(postMixNormWideQ8_1Kernel<3>);
    if (hidden <= 4 * kWideThreads)
      return wide(postMixNormWideQ8_1Kernel<4>);
  }
  hipLaunchKernelGGL(postMixNormQ8_1Kernel, dim3(static_cast<unsigned>(blocks)),
                     dim3(256), 0, s, streams, block_output, gate, stream_mix,
                     scale, residual, normed, q, rows, branches, hidden,
                     feature_gate, gate_activation, epsilon, sum_integer);
  return finish("hip_hyper_connection_post_mix_norm_q8_1");
}
