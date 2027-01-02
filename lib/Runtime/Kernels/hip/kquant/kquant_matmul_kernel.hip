/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The packed layouts and decode formulas follow ggml-common.h and
// ggml-quants.c from llama.cpp at commit
// b21e4de74567f5eef213765c9476a843c2e43f0d. The multi-row MMVQ kernels below
// are ported from llama.cpp's ggml/src/ggml-cuda/mmvq.cu and vecdotq.cuh at
// commit 4c4ca5b18854c973655a62a6164a3ae930ee76b0. llama.cpp is Copyright (c)
// 2023-2026 The ggml authors and is distributed under the MIT License; see
// lib/Runtime/Kernels/licenses/llama.cpp/LICENSE.

#include "hip/kquant_abi.h"
#include "hip_custom_kernels.h"
#include "kquant_dot.h"
#include "kquant_group_view.h"
#include "kquant_swiglu_device.h"
#if !defined(HIP_EP_DEVICE_ONLY)
#include "../autotune/kquant_mmvq/kquant_mmvq_autotune.h"
#endif

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <utility>

namespace {

#if !defined(HIP_EP_DEVICE_ONLY)
using hipdnn_ep::KquantMmvqConfig;
using hipdnn_ep::KquantMmvqRequest;
using hipdnn_ep::KquantMmvqResult;
#endif

constexpr int64_t kBlockElements = HIP_KQUANT_BLOCK_ELEMENTS;
constexpr int64_t kQ8BlockElements = HIP_Q8_1_BLOCK_ELEMENTS;
constexpr int kThreads = 256;
constexpr int kGfx1151MmvqThreads = 32;
constexpr int kFallbackMmvqThreads = 256;
constexpr int kCachedDeviceCount = 16;

using Q4KBlock = hip_kquant_q4_k_block_t;
using Q5KBlock = hip_kquant_q5_k_block_t;
using Q6KBlock = hip_kquant_q6_k_block_t;

// Decode MMVQ quantizes F32 activations in 32-value Q8_1 blocks. llama.cpp's
// CPU K-quant dot uses 256-value Q8_K blocks, so this path is not numerically
// equivalent to that CPU accumulation path.
using Q8_1Block = hip_q8_1_block_t;

// What a Q8_1 block's sum field holds. Prepared activations
// (hip_quantize_q8_1, hip_skip_rms_norm_q8_1) are kSumIntegerForOneRow, the
// layout hip/kquant_abi.h describes; hip_kquant_matmul's Q5_K product reads
// kSumScaleTimesQuantized for one row too.
enum Q8SumMode : int {
  // The F16 d * sum(q).
  kSumScaleTimesQuantized,
  // The signed integer sum(q) bits when the activation is one row, else as
  // kSumScaleTimesQuantized.
  kSumIntegerForOneRow,
};

template <typename Block>
inline constexpr int64_t kWeightBlockElements =
    kquant_view::BlockTraits<Block>::values;

template <typename Block>
inline constexpr int64_t kQ8GroupsPerWeightBlock =
    kWeightBlockElements<Block> / kQ8BlockElements;

__device__ float halfBitsToFloat(uint16_t bits) {
  __half_raw raw;
  raw.x = bits;
  return __half2float(__half(raw));
}

__device__ uint16_t floatToHalfBits(float value) {
  const __half converted = __float2half_rn(value);
  const __half_raw raw = static_cast<__half_raw>(converted);
  return raw.x;
}

__device__ void unpackQ4KScaleMin(int group, const uint8_t *packed,
                                  uint8_t &scale, uint8_t &minimum) {
  if (group < 4) {
    scale = packed[group] & 0x3f;
    minimum = packed[group + 4] & 0x3f;
    return;
  }
  scale = (packed[group + 4] & 0x0f) | ((packed[group - 4] >> 6) << 4);
  minimum = (packed[group + 4] >> 4) | ((packed[group] >> 6) << 4);
}

__device__ __forceinline__ int loadI32(const void *address) {
  int value;
  __builtin_memcpy(&value, address, sizeof(value));
  return value;
}

__device__ __forceinline__ uint32_t loadU32(const void *address) {
  uint32_t value;
  __builtin_memcpy(&value, address, sizeof(value));
  return value;
}

__device__ int signedDot4(int lhs, int rhs, int accumulator) {
#if defined(__HIP_DEVICE_COMPILE__) &&                                         \
    (defined(__GFX11__) || defined(__GFX12__))
  return __builtin_amdgcn_sudot4(true, lhs, true, rhs, accumulator, false);
#elif defined(__HIP_DEVICE_COMPILE__) && defined(__GFX9__)
  return __builtin_amdgcn_sdot4(lhs, rhs, accumulator, false);
#else
  const int8_t *lhsBytes = reinterpret_cast<const int8_t *>(&lhs);
  const int8_t *rhsBytes = reinterpret_cast<const int8_t *>(&rhs);
  for (int i = 0; i < 4; ++i) {
    accumulator += lhsBytes[i] * rhsBytes[i];
  }
  return accumulator;
#endif
}

__device__ __forceinline__ int packQ6KQuants(const Q6KBlock &block,
                                             int firstIndex) {
  const int half = firstIndex / 128;
  const int indexIn128 = firstIndex % 128;
  const int quarter = indexIn128 / 32;
  const int lane = indexIn128 % 32;

  const int lowIndex = half * 64 + lane + ((quarter & 1) ? 32 : 0);
  const uint32_t lowPacked = loadU32(block.ql + lowIndex);
  const uint32_t low = (lowPacked >> (quarter < 2 ? 0 : 4)) & 0x0f0f0f0fU;
  const uint32_t highPacked = loadU32(block.qh + half * 32 + lane);
  const uint32_t high = ((highPacked >> (2 * quarter)) & 0x03030303U) << 4;
  const uint32_t unsignedQuants = low | high;

  // Convert four independent bytes from [0, 63] to signed [-32, 31]
  // without a packed integer subtraction that could borrow across bytes.
  const uint32_t negative = (~unsignedQuants) & 0x20202020U;
  const uint32_t signedQuants = (unsignedQuants & 0x1f1f1f1fU) | negative |
                                (negative << 1) | (negative << 2);
  int result;
  __builtin_memcpy(&result, &signedQuants, sizeof(result));
  return result;
}

__device__ __forceinline__ int packQ5KQuants(const Q5KBlock &block, int group,
                                             int word) {
  const uint32_t packed =
      loadU32(block.qs + (group / 2) * 32 + word * sizeof(uint32_t));
  const uint32_t low =
      (group & 1) != 0 ? (packed >> 4) & 0x0f0f0f0fU : packed & 0x0f0f0f0fU;
  const uint32_t highBits = loadU32(block.qh + word * sizeof(uint32_t));
  const uint32_t high = ((highBits >> group) & 0x01010101U) << 4;
  const uint32_t quants = low | high;
  int result;
  __builtin_memcpy(&result, &quants, sizeof(result));
  return result;
}

__device__ float waveReduceSum(float value) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_down(value, offset);
  }
  return value;
}

__device__ float waveReduceMax(float value) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    value = fmaxf(value, __shfl_down(value, offset));
  }
  return value;
}

__device__ int waveReduceSum(int value) {
  for (int offset = warpSize / 2; offset > 0; offset >>= 1)
    value += __shfl_down(value, offset);
  return value;
}

int resolveQ8SumMode(int sumMode, int64_t totalRows) {
  if (sumMode == kSumIntegerForOneRow && totalRows > 1)
    return kSumScaleTimesQuantized;
  return sumMode;
}

bool validRowCount(int64_t M, int64_t batchCount, int64_t &totalRows) {
  if (M <= 0 || batchCount <= 0 ||
      M > std::numeric_limits<int64_t>::max() / batchCount) {
    return false;
  }
  totalRows = M * batchCount;
  return true;
}

static __device__ __forceinline__ void
quantizeQ8_1Device(const float *__restrict__ activation,
                   Q8_1Block *__restrict__ quantized, int64_t blockCount,
                   int sumMode) {
  const int lane = threadIdx.x % warpSize;
  const int waveInBlock = threadIdx.x / warpSize;
  const int wavesPerBlock = blockDim.x / warpSize;
  const int64_t blockIndex =
      static_cast<int64_t>(blockIdx.x) * wavesPerBlock + waveInBlock;
  if (blockIndex >= blockCount) {
    return;
  }

  const float value = lane < 32 ? activation[blockIndex * 32 + lane] : 0.0f;
  float maximum = waveReduceMax(fabsf(value));
  maximum = __shfl(maximum, 0);
  const float scale = maximum / 127.0f;
  int quant = scale == 0.0f ? 0 : static_cast<int>(roundf(value / scale));
  quant = quant < -127 ? -127 : (quant > 127 ? 127 : quant);
  const int quantizedSum = waveReduceSum(quant);
  if (lane < 32) {
    quantized[blockIndex].qs[lane] = static_cast<int8_t>(quant);
  }
  if (lane == 0) {
    quantized[blockIndex].d = floatToHalfBits(scale);
    if (sumMode == kSumIntegerForOneRow) {
      const int16_t signedSum = static_cast<int16_t>(quantizedSum);
      __builtin_memcpy(&quantized[blockIndex].s, &signedSum, sizeof(signedSum));
    } else {
      quantized[blockIndex].s =
          floatToHalfBits(scale * static_cast<float>(quantizedSum));
    }
  }
}

__global__ void quantizeQ8_1Kernel(const float *__restrict__ activation,
                                   Q8_1Block *__restrict__ quantized,
                                   int64_t blockCount, int sumMode) {
  quantizeQ8_1Device(activation, quantized, blockCount, sumMode);
}

// hip_quantize_q8_1_row_scaled's divisor of a row from its largest
// magnitude: exp(expScale * clamp(ceil(logScale * log(amaxScale * amax)),
// exponentMin, exponentMax)), each step one F32 operation as llama.cpp's graph
// takes them (a power of two for expScale = ln 2).
struct RowScale {
  float amaxScale;
  float logScale;
  float exponentMin;
  float exponentMax;
  float expScale;
};

// A row per workgroup: its largest magnitude, the row's divisor into
// `scales` (times the row's multiplier, when there are any), then each Q8
// block of the row divided by it, one wave a block at a time as in
// quantizeQ8_1Kernel.
__global__ void quantizeQ8_1RowScaledKernel(
    const float *__restrict__ activation, Q8_1Block *__restrict__ quantized,
    float *__restrict__ scales, const float *__restrict__ multipliers,
    int64_t K, int sumMode, RowScale rowScale) {
  __shared__ float waveMaxima[kThreads / 32];
  __shared__ float rowDivisor;
  const int64_t row = blockIdx.x;
  const float *values = activation + row * K;
  const int lane = threadIdx.x % warpSize;
  const int wave = threadIdx.x / warpSize;
  const int waves = blockDim.x / warpSize;

  float maximum = 0.0f;
  for (int64_t i = threadIdx.x; i < K; i += blockDim.x)
    maximum = fmaxf(maximum, fabsf(values[i]));
  maximum = waveReduceMax(maximum);
  if (lane == 0)
    waveMaxima[wave] = maximum;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < waves; ++w)
      maximum = fmaxf(maximum, waveMaxima[w]);
    float exponent = logf(maximum * rowScale.amaxScale);
    exponent = ceilf(exponent * rowScale.logScale);
    exponent =
        fmaxf(fminf(exponent, rowScale.exponentMax), rowScale.exponentMin);
    const float divisor = expf(exponent * rowScale.expScale);
    rowDivisor = divisor;
    scales[row] = multipliers ? divisor * multipliers[row] : divisor;
  }
  __syncthreads();
  const float divisor = rowDivisor;

  const int64_t blocksPerRow = K / 32;
  for (int64_t block = wave; block < blocksPerRow; block += waves) {
    const float value = lane < 32 ? values[block * 32 + lane] / divisor : 0.0f;
    float blockMaximum = waveReduceMax(fabsf(value));
    blockMaximum = __shfl(blockMaximum, 0);
    const float scale = blockMaximum / 127.0f;
    int quant = scale == 0.0f ? 0 : static_cast<int>(roundf(value / scale));
    quant = quant < -127 ? -127 : (quant > 127 ? 127 : quant);
    const int quantizedSum = waveReduceSum(quant);
    Q8_1Block &out = quantized[row * blocksPerRow + block];
    if (lane < 32)
      out.qs[lane] = static_cast<int8_t>(quant);
    if (lane == 0) {
      out.d = floatToHalfBits(scale);
      if (sumMode == kSumIntegerForOneRow) {
        const int16_t signedSum = static_cast<int16_t>(quantizedSum);
        __builtin_memcpy(&out.s, &signedSum, sizeof(signedSum));
      } else {
        out.s = floatToHalfBits(scale * static_cast<float>(quantizedSum));
      }
    }
  }
}

// quantizeQ8_1Kernel of a value made on the way (hip_quantize_q8_1_prologue):
// act(activation * inputScale) times gateAct(gate) when there is a gate.
__global__ void quantizeQ8_1PrologueKernel(
    const float *__restrict__ activation, const float *__restrict__ gate,
    Q8_1Block *__restrict__ quantized, int64_t blockCount, int sumMode,
    float inputScale, int inputActivation, int gateSigmoid) {
  const int lane = threadIdx.x % warpSize;
  const int waveInBlock = threadIdx.x / warpSize;
  const int wavesPerBlock = blockDim.x / warpSize;
  const int64_t blockIndex =
      static_cast<int64_t>(blockIdx.x) * wavesPerBlock + waveInBlock;
  if (blockIndex >= blockCount)
    return;

  float value = 0.0f;
  if (lane < 32) {
    value = activation[blockIndex * 32 + lane] * inputScale;
    if (inputActivation == HIP_KQUANT_QUANTIZE_INPUT_SILU)
      value = value * (1.0f / (1.0f + expf(-value)));
    else if (inputActivation == HIP_KQUANT_QUANTIZE_INPUT_RELU_SQR) {
      value = fmaxf(value, 0.0f);
      value = value * value;
    }
    if (gate) {
      float g = gate[blockIndex * 32 + lane];
      if (gateSigmoid)
        g = 1.0f / (1.0f + expf(-g));
      value = value * g;
    }
  }
  float maximum = waveReduceMax(fabsf(value));
  maximum = __shfl(maximum, 0);
  const float scale = maximum / 127.0f;
  int quant = scale == 0.0f ? 0 : static_cast<int>(roundf(value / scale));
  quant = quant < -127 ? -127 : (quant > 127 ? 127 : quant);
  const int quantizedSum = waveReduceSum(quant);
  if (lane < 32)
    quantized[blockIndex].qs[lane] = static_cast<int8_t>(quant);
  if (lane == 0) {
    quantized[blockIndex].d = floatToHalfBits(scale);
    if (sumMode == kSumIntegerForOneRow) {
      const int16_t signedSum = static_cast<int16_t>(quantizedSum);
      __builtin_memcpy(&quantized[blockIndex].s, &signedSum, sizeof(signedSum));
    } else {
      quantized[blockIndex].s =
          floatToHalfBits(scale * static_cast<float>(quantizedSum));
    }
  }
}

// The values a thread of hip_rms_norm_q8_1's kernel keeps in registers
// between the norm's sum and the quantization; a group wider than that many
// steps of the workgroup reads its values again.
constexpr int kNormKeptSteps = 16;
constexpr int kMaxNormThreads = 1024;

// A group of `groupWidth` values per workgroup (the groups of a row, and the
// rows, one after another in memory), each thread's values its columns
// threadIdx.x + i * blockDim.x: their sum of squares, then each value
// normalized, times gamma and quantized - 32 lanes' values a Q8 block,
// blockDim.x a multiple of 32. With `gate` each value is input times the
// gate's SiLU.
static __device__ __forceinline__ void
rmsNormQuantizeQ8_1Device(const float *__restrict__ input,
                          const float *__restrict__ gate,
                          const float *__restrict__ gamma, int64_t gammaPeriod,
                          Q8_1Block *__restrict__ quantized, int64_t groupWidth,
                          float epsilon, int sumMode) {
  __shared__ float reduction[kMaxNormThreads / 32];
  __shared__ float inverseRms;
  const int64_t start = static_cast<int64_t>(blockIdx.x) * groupWidth;
  const float *weights = gamma + start % gammaPeriod;
  const int64_t steps = groupWidth / blockDim.x;
  const bool kept = steps <= kNormKeptSteps;
  const auto load = [&](int64_t index) {
    float value = input[index];
    if (gate) {
      const float g = gate[index];
      value *= g / (1.0f + expf(-g));
    }
    return value;
  };

  float values[kNormKeptSteps];
  float squares = 0.0f;
  for (int64_t step = 0; step < steps; ++step) {
    const float value = load(start + step * blockDim.x + threadIdx.x);
    squares += value * value;
    if (kept) {
#pragma unroll
      for (int i = 0; i < kNormKeptSteps; ++i)
        if (i == step)
          values[i] = value;
    }
  }
  const int lane = threadIdx.x % warpSize;
  const int wave = threadIdx.x / warpSize;
  squares = waveReduceSum(squares);
  if (lane == 0)
    reduction[wave] = squares;
  __syncthreads();
  if (wave == 0) {
    const float total = waveReduceSum(
        lane < static_cast<int>(blockDim.x / warpSize) ? reduction[lane]
                                                       : 0.0f);
    if (lane == 0)
      inverseRms = rsqrtf(total / static_cast<float>(groupWidth) + epsilon);
  }
  __syncthreads();

  const int blockLane = threadIdx.x % kQ8BlockElements;
  for (int64_t step = 0; step < steps; ++step) {
    const int64_t column = step * blockDim.x + threadIdx.x;
    float value = 0.0f;
    if (kept) {
#pragma unroll
      for (int i = 0; i < kNormKeptSteps; ++i)
        if (i == step)
          value = values[i];
    } else {
      value = load(start + column);
    }
    value *= inverseRms * weights[column];
    // The block's 32 lanes: shuffles of width 32 keep a wave of 64 to its
    // halves.
    float maximum = fabsf(value);
    for (int offset = kQ8BlockElements / 2; offset > 0; offset /= 2)
      maximum = fmaxf(maximum, __shfl_xor(maximum, offset, kQ8BlockElements));
    const float scale = maximum / 127.0f;
    int quant = scale == 0.0f ? 0 : static_cast<int>(roundf(value / scale));
    quant = quant < -127 ? -127 : (quant > 127 ? 127 : quant);
    int quantizedSum = quant;
    for (int offset = kQ8BlockElements / 2; offset > 0; offset /= 2)
      quantizedSum += __shfl_xor(quantizedSum, offset, kQ8BlockElements);
    Q8_1Block &out = quantized[(start + column) / kQ8BlockElements];
    out.qs[blockLane] = static_cast<int8_t>(quant);
    if (blockLane == 0) {
      out.d = floatToHalfBits(scale);
      if (sumMode == kSumIntegerForOneRow) {
        const int16_t signedSum = static_cast<int16_t>(quantizedSum);
        __builtin_memcpy(&out.s, &signedSum, sizeof(signedSum));
      } else {
        out.s = floatToHalfBits(scale * static_cast<float>(quantizedSum));
      }
    }
  }
}

#if !defined(HIP_EP_DEVICE_ONLY)
__global__ void __launch_bounds__(kMaxNormThreads)
    rmsNormQuantizeQ8_1Kernel(const float *__restrict__ input,
                              const float *__restrict__ gate,
                              const float *__restrict__ gamma,
                              int64_t gammaPeriod,
                              Q8_1Block *__restrict__ quantized,
                              int64_t groupWidth, float epsilon, int sumMode) {
  rmsNormQuantizeQ8_1Device(input, gate, gamma, gammaPeriod, quantized,
                            groupWidth, epsilon, sumMode);
}
#endif

/// The inverse RMS of a row of K values from each thread's sum of squares,
/// plus `epsilon`, into `inverseRms` for every thread of the workgroup: each
/// wave's sum by shuffles, then the waves' sums by the first wave.
__device__ void blockInverseRms(float localSumSquares, int64_t K, float epsilon,
                                float *reduction, float *inverseRms) {
  const int lane = threadIdx.x % warpSize;
  const int waveInBlock = threadIdx.x / warpSize;
  const float waveSumSquares = waveReduceSum(localSumSquares);
  if (lane == 0)
    reduction[waveInBlock] = waveSumSquares;
  __syncthreads();
  if (waveInBlock == 0) {
    const float blockSumSquares = waveReduceSum(
        lane < static_cast<int>(blockDim.x / warpSize) ? reduction[lane] : 0.0f);
    if (lane == 0)
      *inverseRms = rsqrtf(blockSumSquares / static_cast<float>(K) + epsilon);
  }
  __syncthreads();
}

/// A wave's Q8_1 block of `value`s, a lane each (lanes past the block's 32,
/// of a 64-lane wave, hold zeros).
__device__ void quantizeQ8Block(float value, int lane, int sumMode,
                                Q8_1Block &block) {
  float maximum = waveReduceMax(fabsf(value));
  maximum = __shfl(maximum, 0);
  const float q8Scale = maximum / 127.0f;
  int quant = q8Scale == 0.0f ? 0 : static_cast<int>(roundf(value / q8Scale));
  quant = quant < -127 ? -127 : (quant > 127 ? 127 : quant);
  const int quantizedSum = waveReduceSum(quant);
  if (lane < kQ8BlockElements)
    block.qs[lane] = static_cast<int8_t>(quant);
  if (lane == 0) {
    block.d = floatToHalfBits(q8Scale);
    if (sumMode == kSumIntegerForOneRow) {
      const int16_t signedSum = static_cast<int16_t>(quantizedSum);
      __builtin_memcpy(&block.s, &signedSum, sizeof(signedSum));
    } else {
      block.s = floatToHalfBits(q8Scale * static_cast<float>(quantizedSum));
    }
  }
}

// A row per workgroup of Threads: as many waves as there are, each Q8 block
// of the row one wave's, so each wave quantizes K / 32 / waves of them one
// after another.
//
// `normalized`, when not null, receives the normalized row too. With
// `rhsScale` the addend `rhs` is first RMS-normalized (rhsEpsilon) and
// multiplied by it (a sandwich norm's post-norm of a block's output).
template <int Threads>
__global__ void addRmsNormQuantizeQ8_1Kernel(
    const float *lhs, const float *rhs, const float *scale, float *residual,
    Q8_1Block *quantized, int64_t K, float epsilon, int sumMode,
    float *normalized, const float *rhsScale, float rhsEpsilon) {
  const int64_t row = blockIdx.x;
  const int64_t rowOffset = row * K;
  const int lane = threadIdx.x % warpSize;
  const int waveInBlock = threadIdx.x / warpSize;
  const int wavesPerBlock = blockDim.x / warpSize;
  const int64_t q8BlocksPerRow = K / kQ8BlockElements;

  // A wave's partial sum each: at least 32 lanes a wave.
  __shared__ float reduction[Threads / 32];
  __shared__ float inverseRms;
  __shared__ float rhsInverseRms;

  // Each thread keeps the sums it makes (columns threadIdx.x + i * blockDim.x)
  // for the quantization, which reads them back block by block: a wave's 32
  // lanes of step i are Q8 block i * waves + wave. Rows wider than that read
  // them back from `residual`.
  constexpr int kKeptSteps = 32;
  const int64_t steps = K / blockDim.x;
  const bool kept = K % blockDim.x == 0 && steps <= kKeptSteps &&
                    blockDim.x / warpSize * kQ8BlockElements == blockDim.x;

  // A row of at most kLoadedSteps columns a thread (a decode step's) is
  // loaded whole before any of it is used, and read by constant indices. The
  // loops below cannot hoist their loads - `residual` may alias an input, and
  // their trip count is not constant - so each step's loads wait for the
  // last step's store. The sums are added in the same order, so the results
  // are the same.
  constexpr int kLoadedSteps = 8;
  if (kept && steps <= kLoadedSteps) {
    float lhsValues[kLoadedSteps], rhsValues[kLoadedSteps],
        weights[kLoadedSteps], rhsWeights[kLoadedSteps];
#pragma unroll
    for (int i = 0; i < kLoadedSteps; ++i) {
      if (i < steps) {
        const int64_t column = threadIdx.x + int64_t{i} * blockDim.x;
        lhsValues[i] = lhs[rowOffset + column];
        rhsValues[i] = rhs[rowOffset + column];
        weights[i] = scale[column];
        if (rhsScale)
          rhsWeights[i] = rhsScale[column];
      }
    }
    if (rhsScale) {
      float rhsSquares = 0.0f;
#pragma unroll
      for (int i = 0; i < kLoadedSteps; ++i)
        if (i < steps)
          rhsSquares += rhsValues[i] * rhsValues[i];
      blockInverseRms(rhsSquares, K, rhsEpsilon, reduction, &rhsInverseRms);
    }
    float localSumSquares = 0.0f;
#pragma unroll
    for (int i = 0; i < kLoadedSteps; ++i) {
      if (i < steps) {
        const float addend = rhsScale
                                 ? rhsValues[i] * rhsInverseRms * rhsWeights[i]
                                 : rhsValues[i];
        lhsValues[i] += addend;
        residual[rowOffset + threadIdx.x + int64_t{i} * blockDim.x] =
            lhsValues[i];
        localSumSquares += lhsValues[i] * lhsValues[i];
      }
    }
    blockInverseRms(localSumSquares, K, epsilon, reduction, &inverseRms);
#pragma unroll
    for (int i = 0; i < kLoadedSteps; ++i) {
      if (i < steps) {
        const int64_t q8Block = waveInBlock + int64_t{i} * wavesPerBlock;
        const float value = lhsValues[i] * inverseRms * weights[i];
        if (normalized)
          normalized[rowOffset + q8Block * kQ8BlockElements + lane] = value;
        quantizeQ8Block(value, lane, sumMode,
                        quantized[row * q8BlocksPerRow + q8Block]);
      }
    }
    return;
  }

  if (rhsScale) {
    float rhsSquares = 0.0f;
    for (int64_t column = threadIdx.x; column < K; column += blockDim.x)
      rhsSquares += rhs[rowOffset + column] * rhs[rowOffset + column];
    blockInverseRms(rhsSquares, K, rhsEpsilon, reduction, &rhsInverseRms);
  }

  float sums[kKeptSteps], scales[kKeptSteps];
  float localSumSquares = 0.0f;
  for (int64_t column = threadIdx.x, step = 0; column < K;
       column += blockDim.x, ++step) {
    const int64_t index = rowOffset + column;
    const float addend =
        rhsScale ? rhs[index] * rhsInverseRms * rhsScale[column] : rhs[index];
    const float value = lhs[index] + addend;
    residual[index] = value;
    localSumSquares += value * value;
    if (kept) {
      const float weight = scale[column];
#pragma unroll
      for (int i = 0; i < kKeptSteps; ++i)
        if (i == step) {
          sums[i] = value;
          scales[i] = weight;
        }
    }
  }
  blockInverseRms(localSumSquares, K, epsilon, reduction, &inverseRms);

  for (int64_t q8Block = waveInBlock, step = 0; q8Block < q8BlocksPerRow;
       q8Block += wavesPerBlock, ++step) {
    const int64_t column = q8Block * kQ8BlockElements + lane;
    float value = 0.0f;
    if (lane < kQ8BlockElements) {
      float sum = 0.0f, weight = 0.0f;
      if (kept) {
#pragma unroll
        for (int i = 0; i < kKeptSteps; ++i)
          if (i == step) {
            sum = sums[i];
            weight = scales[i];
          }
      } else {
        sum = residual[rowOffset + column];
        weight = scale[column];
      }
      value = sum * inverseRms * weight;
      if (normalized)
        normalized[rowOffset + column] = value;
    }
    quantizeQ8Block(value, lane, sumMode,
                    quantized[row * q8BlocksPerRow + q8Block]);
  }
}

/// addRmsNormQuantizeQ8_1Kernel for many rows: a row per workgroup of
/// Threads, each thread four columns at a time (float4) in up to MaxChunks
/// chunks kept in registers, eight lanes a Q8_1 block. The quantization is
/// the same arithmetic; only the order of the row's squared sum differs.
/// Every float pointer is 16-byte aligned and K a multiple of 32.
template <int Threads, int MaxChunks>
__global__ void __launch_bounds__(Threads)
    addRmsNormQuantizeRowsKernel(const float *lhs, const float *rhs,
                                 const float *scale, float *residual,
                                 Q8_1Block *quantized, int64_t K, float epsilon,
                                 int sumMode, float *normalized,
                                 const float *rhsScale, float rhsEpsilon) {
  constexpr int kLanesPerBlock = kQ8BlockElements / 4;
  __shared__ float reduction[Threads / 32];
  __shared__ float inverseRms;
  const int64_t row = blockIdx.x;
  const int64_t chunks = K / 4;
  const float4 *lhsRow = reinterpret_cast<const float4 *>(lhs + row * K);
  const float4 *rhsRow = reinterpret_cast<const float4 *>(rhs + row * K);
  float4 *residualRow = reinterpret_cast<float4 *>(residual + row * K);
  const float4 *weights = reinterpret_cast<const float4 *>(scale);
  const int lane = threadIdx.x % warpSize;
  const int wave = threadIdx.x / warpSize;
  const auto chunkOf = [&](int i) {
    return static_cast<int64_t>(threadIdx.x) + i * Threads;
  };
  // The sum of `x` over the workgroup, to every thread.
  const auto blockSum = [&](float x, float &out) {
    x = waveReduceSum(x);
    if (lane == 0)
      reduction[wave] = x;
    __syncthreads();
    if (wave == 0) {
      const float total =
          waveReduceSum(lane < Threads / warpSize ? reduction[lane] : 0.0f);
      if (lane == 0)
        out = total;
    }
    __syncthreads();
  };

  float4 values[MaxChunks];
  float rhsFactor = 1.0f;
  if (rhsScale) {
    float squares = 0.0f;
#pragma unroll
    for (int i = 0; i < MaxChunks; ++i)
      if (chunkOf(i) < chunks) {
        const float4 r = rhsRow[chunkOf(i)];
        squares += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
      }
    blockSum(squares, inverseRms);
    rhsFactor = rsqrtf(inverseRms / static_cast<float>(K) + rhsEpsilon);
  }
  float squares = 0.0f;
#pragma unroll
  for (int i = 0; i < MaxChunks; ++i) {
    if (chunkOf(i) >= chunks)
      continue;
    const float4 l = lhsRow[chunkOf(i)];
    float4 r = rhsRow[chunkOf(i)];
    if (rhsScale) {
      const float4 w = reinterpret_cast<const float4 *>(rhsScale)[chunkOf(i)];
      r = make_float4(r.x * rhsFactor * w.x, r.y * rhsFactor * w.y,
                      r.z * rhsFactor * w.z, r.w * rhsFactor * w.w);
    }
    const float4 v = make_float4(l.x + r.x, l.y + r.y, l.z + r.z, l.w + r.w);
    residualRow[chunkOf(i)] = v;
    squares += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    values[i] = v;
  }
  blockSum(squares, inverseRms);
  const float factor = rsqrtf(inverseRms / static_cast<float>(K) + epsilon);

#pragma unroll
  for (int i = 0; i < MaxChunks; ++i) {
    // K is whole Q8_1 blocks: a block's eight lanes are all in or all out.
    if (chunkOf(i) >= chunks)
      continue;
    const float4 w = weights[chunkOf(i)];
    const float4 v =
        make_float4(values[i].x * factor * w.x, values[i].y * factor * w.y,
                    values[i].z * factor * w.z, values[i].w * factor * w.w);
    if (normalized)
      reinterpret_cast<float4 *>(normalized + row * K)[chunkOf(i)] = v;
    float maximum =
        fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int offset = kLanesPerBlock / 2; offset > 0; offset /= 2)
      maximum = fmaxf(maximum, __shfl_xor(maximum, offset, kLanesPerBlock));
    const float q8Scale = maximum / 127.0f;
    const auto quantize = [&](float x) {
      int quant = q8Scale == 0.0f ? 0 : static_cast<int>(roundf(x / q8Scale));
      return quant < -127 ? -127 : (quant > 127 ? 127 : quant);
    };
    const int q0 = quantize(v.x), q1 = quantize(v.y), q2 = quantize(v.z),
              q3 = quantize(v.w);
    int quantizedSum = q0 + q1 + q2 + q3;
    for (int offset = kLanesPerBlock / 2; offset > 0; offset /= 2)
      quantizedSum += __shfl_xor(quantizedSum, offset, kLanesPerBlock);
    Q8_1Block &out = quantized[(row * K + chunkOf(i) * 4) / kQ8BlockElements];
    const int inBlock = static_cast<int>(chunkOf(i) % kLanesPerBlock);
    *reinterpret_cast<uint32_t *>(out.qs + inBlock * 4) =
        (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) |
        (static_cast<uint32_t>(q3 & 0xff) << 24);
    if (inBlock == 0) {
      out.d = floatToHalfBits(q8Scale);
      if (sumMode == kSumIntegerForOneRow) {
        const int16_t signedSum = static_cast<int16_t>(quantizedSum);
        __builtin_memcpy(&out.s, &signedSum, sizeof(signedSum));
      } else {
        out.s = floatToHalfBits(q8Scale * static_cast<float>(quantizedSum));
      }
    }
  }
}

__device__ __forceinline__ void loadQ8_1(const Q8_1Block &activation,
                                         int (&words)[8], float &scale,
                                         float &sumPayload) {
#pragma unroll
  for (int word = 0; word < 8; ++word) {
    words[word] = loadI32(activation.qs + word * sizeof(int));
  }
  scale = halfBitsToFloat(activation.d);
  sumPayload = __uint_as_float(static_cast<uint32_t>(activation.s));
}

__device__ __forceinline__ uint16_t decodeQ8SumBits(float payload) {
  return static_cast<uint16_t>(__float_as_uint(payload));
}

/// A sum over `Lanes` lanes (0: the whole wave).
template <int Lanes>
__device__ __forceinline__ float laneGroupSum(float value) {
  const int lanes = Lanes ? Lanes : warpSize;
  for (int offset = lanes / 2; offset > 0; offset >>= 1)
    value += __shfl_xor(value, offset, lanes);
  return value;
}

/// A product's values quantized as they are written (the `_q8out` entry
/// points): the F32 values are written as ever, and the lane group that
/// writes the last of a Q8 block's 32 values - counted in `counters`, which
/// are zero between launches - reads the block back and writes it in Q8_1,
/// `activation` (as hip_quantize_q8_1_prologue's: 0 none, 2 max(v, 0)
/// squared) applied first, bit for bit as hip_quantize_q8_1_prologue would.
/// Off when `blocks` is null.
struct Q8Out {
  Q8_1Block *blocks = nullptr;
  unsigned *counters = nullptr;
  int activation = 0;
  int sumMode = kSumIntegerForOneRow;
};

/// After a lane group's lane 0 wrote `count` values of one Q8 block from
/// `values[first]`: the block, by the group whose values complete it. Every
/// lane of the group calls it.
template <int Lanes>
__device__ void finishQ8(const Q8Out &q8, const float *values, int64_t first,
                         int count, int lane) {
  const int lanes = Lanes ? Lanes : warpSize;
  const int64_t block = first / kQ8BlockElements;
  int last = 0;
  if (lane == 0) {
    __threadfence();
    last =
        atomicAdd(&q8.counters[block], static_cast<unsigned>(count)) + count ==
        kQ8BlockElements;
  }
  if (!__shfl(last, 0, lanes))
    return;
  __threadfence();
  // Each lane `perLane` adjacent values of the block: at most four in a
  // group of eight lanes or more.
  constexpr int kMaxPerLane =
      kQ8BlockElements / (Lanes != 0 && Lanes < 8 ? Lanes : 8);
  const int perLane = lanes >= kQ8BlockElements ? 1 : kQ8BlockElements / lanes;
  float v[kMaxPerLane];
  float maximum = 0.0f;
#pragma unroll
  for (int i = 0; i < kMaxPerLane; ++i) {
    const int column = lane * perLane + i;
    v[i] = 0.0f;
    if (i < perLane && column < kQ8BlockElements) {
      float value =
          __hip_atomic_load(values + block * kQ8BlockElements + column,
                            __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
      if (q8.activation == 2) {
        value = fmaxf(value, 0.0f);
        value = value * value;
      }
      v[i] = value;
      maximum = fmaxf(maximum, fabsf(value));
    }
  }
  for (int offset = lanes / 2; offset > 0; offset /= 2)
    maximum = fmaxf(maximum, __shfl_xor(maximum, offset, lanes));
  const float scale = maximum / 127.0f;
  int quantizedSum = 0;
  Q8_1Block &out = q8.blocks[block];
#pragma unroll
  for (int i = 0; i < kMaxPerLane; ++i) {
    const int column = lane * perLane + i;
    if (i < perLane && column < kQ8BlockElements) {
      int quant = scale == 0.0f ? 0 : static_cast<int>(roundf(v[i] / scale));
      quant = quant < -127 ? -127 : (quant > 127 ? 127 : quant);
      out.qs[column] = static_cast<int8_t>(quant);
      quantizedSum += quant;
    }
  }
  for (int offset = lanes / 2; offset > 0; offset /= 2)
    quantizedSum += __shfl_xor(quantizedSum, offset, lanes);
  if (lane == 0) {
    out.d = floatToHalfBits(scale);
    if (q8.sumMode == kSumIntegerForOneRow) {
      const int16_t signedSum = static_cast<int16_t>(quantizedSum);
      __builtin_memcpy(&out.s, &signedSum, sizeof(signedSum));
    } else {
      out.s = floatToHalfBits(scale * static_cast<float>(quantizedSum));
    }
    __hip_atomic_store(&q8.counters[block], 0u, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_AGENT);
  }
}

__device__ __forceinline__ float decodeQ8StoredSum(float payload) {
  return halfBitsToFloat(decodeQ8SumBits(payload));
}

__device__ __forceinline__ int decodeQ8IntegerSum(float payload) {
  const uint16_t bits = decodeQ8SumBits(payload);
  int16_t sum;
  __builtin_memcpy(&sum, &bits, sizeof(sum));
  return sum;
}

template <bool UseIntegerSum>
__device__ __forceinline__ float
dotQ4KQ8_1Impl(const Q4KBlock &weight, int group, const int *activationWords,
               float activationScale, float activationSumPayload) {
  const int pair = group / 2;
  const bool highNibble = (group & 1) != 0;
  const uint8_t *weightBytes = weight.qs + static_cast<int64_t>(pair) * 32;
  int dot = 0;
  for (int word = 0; word < 8; ++word) {
    const uint32_t packed = loadU32(weightBytes + word * sizeof(uint32_t));
    const int quants = static_cast<int>(highNibble ? (packed >> 4) & 0x0f0f0f0fU
                                                   : packed & 0x0f0f0f0fU);
    dot = kquant_sudot4(activationWords[word], quants, dot);
  }

  uint8_t scale;
  uint8_t minimum;
  unpackQ4KScaleMin(group, weight.scales, scale, minimum);
  const float activationSum =
      UseIntegerSum
          ? activationScale *
                static_cast<float>(decodeQ8IntegerSum(activationSumPayload))
          : decodeQ8StoredSum(activationSumPayload);
  return halfBitsToFloat(weight.d) * activationScale *
             static_cast<float>(scale * dot) -
         halfBitsToFloat(weight.dmin) * static_cast<float>(minimum) *
             activationSum;
}

__device__ __forceinline__ float dotQ4KQ8_1(const Q4KBlock &weight, int group,
                                            const int *activationWords,
                                            float activationScale,
                                            float activationSumPayload) {
  return dotQ4KQ8_1Impl<false>(weight, group, activationWords, activationScale,
                               activationSumPayload);
}

__device__ __forceinline__ float
dotQ4KQ8_1IntegerSum(const Q4KBlock &weight, int group,
                     const int *activationWords, float activationScale,
                     float activationSumPayload) {
  return dotQ4KQ8_1Impl<true>(weight, group, activationWords, activationScale,
                              activationSumPayload);
}

template <bool UseIntegerSum>
__device__ __forceinline__ float
dotQ5KQ8_1Impl(const Q5KBlock &weight, int group, const int *activationWords,
               float activationScale, float activationSumPayload) {
  int dot = 0;
  for (int word = 0; word < 8; ++word) {
    dot = kquant_sudot4(activationWords[word],
                        packQ5KQuants(weight, group, word), dot);
  }
  uint8_t scale;
  uint8_t minimum;
  unpackQ4KScaleMin(group, weight.scales, scale, minimum);
  const float activationSum =
      UseIntegerSum
          ? activationScale *
                static_cast<float>(decodeQ8IntegerSum(activationSumPayload))
          : decodeQ8StoredSum(activationSumPayload);
  return halfBitsToFloat(weight.d) * activationScale *
             static_cast<float>(scale * dot) -
         halfBitsToFloat(weight.dmin) * static_cast<float>(minimum) *
             activationSum;
}

__device__ __forceinline__ float dotQ5KQ8_1(const Q5KBlock &weight, int group,
                                            const int *activationWords,
                                            float activationScale,
                                            float activationSumPayload) {
  return dotQ5KQ8_1Impl<false>(weight, group, activationWords, activationScale,
                               activationSumPayload);
}

__device__ __forceinline__ float
dotQ5KQ8_1IntegerSum(const Q5KBlock &weight, int group,
                     const int *activationWords, float activationScale,
                     float activationSumPayload) {
  return dotQ5KQ8_1Impl<true>(weight, group, activationWords, activationScale,
                              activationSumPayload);
}

__device__ __forceinline__ float dotQ6KQ8_1(const Q6KBlock &weight, int group,
                                            const int *activationWords,
                                            float activationScale, float) {
  int lowDot = 0;
  int highDot = 0;
  const int base = group * 32;
  for (int word = 0; word < 4; ++word) {
    lowDot = signedDot4(activationWords[word],
                        packQ6KQuants(weight, base + word * 4), lowDot);
    highDot = signedDot4(activationWords[word + 4],
                         packQ6KQuants(weight, base + 16 + word * 4), highDot);
  }
  const int scaleIndex = group * 2;
  const int scaledDot = weight.scales[scaleIndex] * lowDot +
                        weight.scales[scaleIndex + 1] * highDot;
  return halfBitsToFloat(weight.d) * activationScale *
         static_cast<float>(scaledDot);
}

/// The Q8_1 product of a format read through a group view
/// (kquant_group_view.h); it sums the activation's quants itself where the
/// format has a minimum, so it reads no sum field.
template <typename Block>
__device__ __forceinline__ float dotViewQ8_1(const Block &weight, int group,
                                             const int *activationWords,
                                             float activationScale, float) {
  kquant_view::GroupView view;
  unpackGroup(weight, group, view);
  return kquant_view::dotView(view, activationWords, activationScale);
}

/// The row tile of a group-view format: unpacked once, then read against
/// every row of the tile.
template <int TileM, typename Block,
          std::enable_if_t<kquant_view::kHasGroupView<Block>, int> = 0>
__device__ void accumulateQ8Tile(const Block &weight, int group,
                                 const Q8_1Block *activation,
                                 int64_t activationRowStride, int validRows,
                                 float (&sums)[TileM]) {
  kquant_view::GroupView view;
  unpackGroup(weight, group, view);
#pragma unroll
  for (int row = 0; row < TileM; ++row) {
    if (row < validRows) {
      const Q8_1Block &block = activation[row * activationRowStride];
      int words[8];
      __builtin_memcpy(words, block.qs, sizeof(words));
      sums[row] += kquant_view::dotView(view, words, halfBitsToFloat(block.d));
    }
  }
}

template <int TileM>
__device__ void accumulateQ8Tile(const Q4KBlock &weight, int group,
                                 const Q8_1Block *activation,
                                 int64_t activationRowStride, int validRows,
                                 float (&sums)[TileM]) {
  int dots[TileM] = {};
  const int pair = group / 2;
  const bool highNibble = (group & 1) != 0;
  const uint8_t *weightBytes = weight.qs + static_cast<int64_t>(pair) * 32;
  for (int word = 0; word < 8; ++word) {
    const uint32_t packed = loadU32(weightBytes + word * sizeof(uint32_t));
    const int quants = static_cast<int>(highNibble ? (packed >> 4) & 0x0f0f0f0fU
                                                   : packed & 0x0f0f0f0fU);
#pragma unroll
    for (int row = 0; row < TileM; ++row) {
      if (row < validRows) {
        const int activationWord = loadI32(
            activation[row * activationRowStride].qs + word * sizeof(int));
        dots[row] = kquant_sudot4(activationWord, quants, dots[row]);
      }
    }
  }

  uint8_t scale;
  uint8_t minimum;
  unpackQ4KScaleMin(group, weight.scales, scale, minimum);
  const float weightScale = halfBitsToFloat(weight.d) * scale;
  const float weightMinimum = halfBitsToFloat(weight.dmin) * minimum;
#pragma unroll
  for (int row = 0; row < TileM; ++row) {
    if (row < validRows) {
      const float activationScale =
          halfBitsToFloat(activation[row * activationRowStride].d);
      const float activationSum =
          halfBitsToFloat(activation[row * activationRowStride].s);
      sums[row] += activationScale * weightScale * dots[row] -
                   weightMinimum * activationSum;
    }
  }
}

template <int TileM>
__device__ void accumulateQ8Tile(const Q5KBlock &weight, int group,
                                 const Q8_1Block *activation,
                                 int64_t activationRowStride, int validRows,
                                 float (&sums)[TileM]) {
  int dots[TileM] = {};
  for (int word = 0; word < 8; ++word) {
    const int quants = packQ5KQuants(weight, group, word);
#pragma unroll
    for (int row = 0; row < TileM; ++row) {
      if (row < validRows) {
        const int activationWord = loadI32(
            activation[row * activationRowStride].qs + word * sizeof(int));
        dots[row] = kquant_sudot4(activationWord, quants, dots[row]);
      }
    }
  }

  uint8_t scale;
  uint8_t minimum;
  unpackQ4KScaleMin(group, weight.scales, scale, minimum);
  const float weightScale = halfBitsToFloat(weight.d) * scale;
  const float weightMinimum = halfBitsToFloat(weight.dmin) * minimum;
#pragma unroll
  for (int row = 0; row < TileM; ++row) {
    if (row < validRows) {
      const float activationScale =
          halfBitsToFloat(activation[row * activationRowStride].d);
      const float activationSum =
          halfBitsToFloat(activation[row * activationRowStride].s);
      sums[row] += activationScale * weightScale * dots[row] -
                   weightMinimum * activationSum;
    }
  }
}

template <int TileM>
__device__ void accumulateQ8Tile(const Q6KBlock &weight, int group,
                                 const Q8_1Block *activation,
                                 int64_t activationRowStride, int validRows,
                                 float (&sums)[TileM]) {
  int lowDots[TileM] = {};
  int highDots[TileM] = {};
  const int base = group * 32;
  for (int word = 0; word < 4; ++word) {
    const int lowQuants = packQ6KQuants(weight, base + word * 4);
    const int highQuants = packQ6KQuants(weight, base + 16 + word * 4);
#pragma unroll
    for (int row = 0; row < TileM; ++row) {
      if (row < validRows) {
        const int8_t *activationBytes =
            activation[row * activationRowStride].qs;
        lowDots[row] = signedDot4(loadI32(activationBytes + word * sizeof(int)),
                                  lowQuants, lowDots[row]);
        highDots[row] =
            signedDot4(loadI32(activationBytes + (word + 4) * sizeof(int)),
                       highQuants, highDots[row]);
      }
    }
  }

  const int scaleIndex = group * 2;
  const float weightScale = halfBitsToFloat(weight.d);
#pragma unroll
  for (int row = 0; row < TileM; ++row) {
    if (row < validRows) {
      const int scaledDot = weight.scales[scaleIndex] * lowDots[row] +
                            weight.scales[scaleIndex + 1] * highDots[row];
      sums[row] += weightScale *
                   halfBitsToFloat(activation[row * activationRowStride].d) *
                   static_cast<float>(scaledDot);
    }
  }
}

// One lane group of `Lanes` (0: a wave) per output column of one activation
// row.
template <typename Block,
          float (*Dot)(const Block &, int, const int *, float, float),
          int Lanes>
static __device__ __forceinline__ void
kquantMmvqDevice(const Q8_1Block *__restrict__ activation,
                 const Block *__restrict__ packedWeights,
                 float *__restrict__ output, int64_t N, int64_t K,
                 int64_t taskCount, Q8Out q8) {
  const int lanes = Lanes ? Lanes : warpSize;
  const int lane = threadIdx.x % lanes;
  const int64_t task = static_cast<int64_t>(blockIdx.x) * (blockDim.x / lanes) +
                       threadIdx.x / lanes;
  if (task >= taskCount) {
    return;
  }

  const int64_t outputColumn = task % N;
  const int64_t activationRow = task / N;
  const int64_t activationBlocksPerRow = K / kQ8BlockElements;
  constexpr int64_t groupsPerWeightBlock = kQ8GroupsPerWeightBlock<Block>;
  const int64_t weightBlocksPerRow = K / kWeightBlockElements<Block>;
  const Q8_1Block *activationData =
      activation + activationRow * activationBlocksPerRow;
  const Block *weightData = packedWeights + outputColumn * weightBlocksPerRow;

  float sum = 0.0f;
  for (int64_t group = lane; group < activationBlocksPerRow; group += lanes) {
    int activationWords[8];
    float activationScale;
    float activationSum;
    loadQ8_1(activationData[group], activationWords, activationScale,
             activationSum);
    sum += Dot(weightData[group / groupsPerWeightBlock],
               group % groupsPerWeightBlock, activationWords, activationScale,
               activationSum);
  }
  sum = laneGroupSum<Lanes>(sum);
  if (lane == 0) {
    output[activationRow * N + outputColumn] = sum;
  }
  if (q8.blocks)
    finishQ8<Lanes>(q8, output, activationRow * N + outputColumn, 1, lane);
}

template <typename Block,
          float (*Dot)(const Block &, int, const int *, float, float),
          int Lanes>
__global__ void kquantMmvqKernel(const Q8_1Block *__restrict__ activation,
                                 const Block *__restrict__ packedWeights,
                                 float *__restrict__ output, int64_t N,
                                 int64_t K, int64_t taskCount, Q8Out q8) {
  kquantMmvqDevice<Block, Dot, Lanes>(activation, packedWeights, output, N, K,
                                      taskCount, q8);
}

/// The projections of one activation row a single MMVQ launch runs: part p's
/// output columns are tasks [first[p], first[p + 1]).
constexpr int kMaxMmvqParts = HIP_KQUANT_MAX_PARTS;
struct MmvqParts {
  const void *weights[kMaxMmvqParts];
  float *outputs[kMaxMmvqParts];
  int64_t first[kMaxMmvqParts + 1];
  int count;
};

// kquantMmvqKernel over several projections of the same row: one wave per
// output column of whichever part the task falls in.
template <typename Block,
          float (*Dot)(const Block &, int, const int *, float, float),
          int Lanes>
__global__ void kquantMmvqPartsKernel(const Q8_1Block *__restrict__ activation,
                                      MmvqParts parts, int64_t K) {
  const int lanes = Lanes ? Lanes : warpSize;
  const int lane = threadIdx.x % lanes;
  const int64_t task = static_cast<int64_t>(blockIdx.x) * (blockDim.x / lanes) +
                       threadIdx.x / lanes;
  if (task >= parts.first[parts.count])
    return;
  int part = 0;
  while (task >= parts.first[part + 1])
    ++part;
  const int64_t outputColumn = task - parts.first[part];
  const int64_t activationBlocksPerRow = K / kQ8BlockElements;
  constexpr int64_t groupsPerWeightBlock = kQ8GroupsPerWeightBlock<Block>;
  const Block *weightData = static_cast<const Block *>(parts.weights[part]) +
                            outputColumn * (K / kWeightBlockElements<Block>);
  float sum = 0.0f;
  for (int64_t group = lane; group < activationBlocksPerRow; group += lanes) {
    int activationWords[8];
    float activationScale;
    float activationSum;
    loadQ8_1(activation[group], activationWords, activationScale,
             activationSum);
    sum += Dot(weightData[group / groupsPerWeightBlock],
               group % groupsPerWeightBlock, activationWords, activationScale,
               activationSum);
  }
  sum = laneGroupSum<Lanes>(sum);
  if (lane == 0)
    parts.outputs[part][outputColumn] = sum;
}

//===----------------------------------------------------------------------===//
// A few rows: llama.cpp's MMVQ (mmvq.cu mul_mat_vec_q with ncols_dst > 1, and
// the vec_dot_*_q8_1 of vecdotq.cuh) for the K-quants, as it runs on RDNA 3.5
// (one wave a block, one output column a block). Each thread reads `vdr`
// 32-bit words of a weight block and their activations, column after column:
// the weights stream from memory once for every row.
//===----------------------------------------------------------------------===//

template <typename Block> struct MmvqColumnsTraits;
template <> struct MmvqColumnsTraits<Q4KBlock> {
  static constexpr int qi = 32, vdr = 2;
};
template <> struct MmvqColumnsTraits<Q5KBlock> {
  static constexpr int qi = 32, vdr = 2;
};
template <> struct MmvqColumnsTraits<Q6KBlock> {
  static constexpr int qi = 32, vdr = 2;
};

/// Whether the format has llama.cpp's few-row kernel; the others take the
/// row tiles.
template <typename Block, typename = void>
inline constexpr bool kHasMmvqColumns = false;
template <typename Block>
inline constexpr bool kHasMmvqColumns<
    Block, std::void_t<decltype(MmvqColumnsTraits<Block>::qi)>> = true;

/// An activation block's scale (ds.x).
__device__ __forceinline__ float q8Scale(const Q8_1Block &block) {
  return halfBitsToFloat(block.d);
}

/// The scale and minimum bytes of Q4_K / Q5_K sub-blocks 2j, 2j + 1.
__device__ __forceinline__ void columnsScaleMin(const uint8_t *packed,
                                                int bq8Offset, uint8_t (&sc)[2],
                                                uint8_t (&m)[2]) {
  const int j = bq8Offset / 2;
  const int jm = j & 1;
  auto half = [&](int i) {
    uint16_t value;
    __builtin_memcpy(&value, packed + 2 * i, sizeof(value));
    return static_cast<uint32_t>(value);
  };
  const uint32_t s0 = half(jm + 0), s2 = half(jm + 2), s4 = half(jm + 4);
  const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
  const uint16_t aux0 = static_cast<uint16_t>(
      ((s0 & 0x3f3f) & ~hi) |
      ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
  const uint16_t aux1 = static_cast<uint16_t>(
      ((s2 & 0x3f3f) & ~hi) |
      ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
  sc[0] = static_cast<uint8_t>(aux0);
  sc[1] = static_cast<uint8_t>(aux0 >> 8);
  m[0] = static_cast<uint8_t>(aux1);
  m[1] = static_cast<uint8_t>(aux1 >> 8);
}

// vec_dot_q4_K_q8_1
__device__ __forceinline__ float vecDotColumns(const Q4KBlock &w,
                                               const Q8_1Block *y, int iqs) {
  constexpr int qr = 2;
  const int bq8Offset = qr * ((iqs / 2) / 4);
  const uint8_t *q4 = w.qs + 16 * bq8Offset + 4 * ((iqs / 2) % 4);
  const int v0 = loadI32(q4), v1 = loadI32(q4 + 16);
  uint8_t sc[2], m[2];
  columnsScaleMin(w.scales, bq8Offset, sc, m);
  float sumD = 0.0f, sumM = 0.0f;
#pragma unroll
  for (int i = 0; i < qr; ++i) {
    const Q8_1Block &b = y[bq8Offset + i];
    const int8_t *q8 = b.qs + 4 * ((iqs / 2) % 4);
    const int u0 = loadI32(q8), u1 = loadI32(q8 + 16);
    const int dot1 =
        signedDot4((v1 >> (4 * i)) & 0x0F0F0F0F, u1,
                   signedDot4((v0 >> (4 * i)) & 0x0F0F0F0F, u0, 0));
    const int dot2 = signedDot4(0x01010101, u1, signedDot4(0x01010101, u0, 0));
    const float d8 = q8Scale(b);
    sumD += d8 * (dot1 * sc[i]);
    sumM += d8 * (dot2 * m[i]);
  }
  return halfBitsToFloat(w.d) * sumD - halfBitsToFloat(w.dmin) * sumM;
}

// vec_dot_q5_K_q8_1
__device__ __forceinline__ float vecDotColumns(const Q5KBlock &w,
                                               const Q8_1Block *y, int iqs) {
  constexpr int qr = 2;
  const int bq8Offset = qr * ((iqs / 2) / 4);
  const uint8_t *ql = w.qs + 16 * bq8Offset + 4 * ((iqs / 2) % 4);
  const uint8_t *qh = w.qh + 4 * ((iqs / 2) % 4);
  const int vl0 = loadI32(ql), vl1 = loadI32(ql + 16);
  const int vh0 = loadI32(qh) >> bq8Offset, vh1 = loadI32(qh + 16) >> bq8Offset;
  uint8_t sc[2], m[2];
  columnsScaleMin(w.scales, bq8Offset, sc, m);
  float sumD = 0.0f, sumM = 0.0f;
#pragma unroll
  for (int i = 0; i < qr; ++i) {
    const Q8_1Block &b = y[bq8Offset + i];
    const int8_t *q8 = b.qs + 4 * ((iqs / 2) % 4);
    const int u0 = loadI32(q8), u1 = loadI32(q8 + 16);
    const int v0 =
        ((vl0 >> (4 * i)) & 0x0F0F0F0F) | (((vh0 >> i) << 4) & 0x10101010);
    const int v1 =
        ((vl1 >> (4 * i)) & 0x0F0F0F0F) | (((vh1 >> i) << 4) & 0x10101010);
    const int dot1 = signedDot4(v0, u0, signedDot4(v1, u1, 0));
    const int dot2 = signedDot4(0x01010101, u0, signedDot4(0x01010101, u1, 0));
    const float d8 = q8Scale(b);
    sumD += d8 * (dot1 * sc[i]);
    sumM += d8 * (dot2 * m[i]);
  }
  return halfBitsToFloat(w.d) * sumD - halfBitsToFloat(w.dmin) * sumM;
}

// vec_dot_q6_K_q8_1
__device__ __forceinline__ float vecDotColumns(const Q6KBlock &w,
                                               const Q8_1Block *y, int iqs) {
  constexpr int qr = 2, vdr = 2, qi = 32;
  const int bq8Offset = 2 * qr * (iqs / (qi / 2)) + (iqs % (qi / 2)) / (qi / 4);
  const int scaleOffset =
      (qi / 4) * (iqs / (qi / 2)) + (iqs % (qi / 2)) / (qi / 8);
  const int vhShift = 2 * ((iqs % (qi / 2)) / (qi / 4));
  int vl[vdr], vh[vdr];
#pragma unroll
  for (int j = 0; j < vdr; ++j) {
    vl[j] = loadI32(w.ql + 4 * (iqs + j));
    vh[j] = loadI32(w.qh +
                    4 * ((qi / 4) * (iqs / (qi / 2)) + iqs % (qi / 4) + j)) >>
            vhShift;
  }
  const int8_t *scales = w.scales + scaleOffset;
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < qr; ++i) {
    const Q8_1Block &b = y[bq8Offset + 2 * i];
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < vdr; ++j) {
      const int u = loadI32(b.qs + 4 * (iqs % 8 + j));
      const int vil = (vl[j] >> (4 * i)) & 0x0F0F0F0F;
      const int vih = ((vh[j] >> (4 * i)) << 4) & 0x30303030;
      // (vil | vih) - 32 for each byte; the - 32 is the second product
      sumi = signedDot4(vil | vih, u, sumi);
      sumi = signedDot4(static_cast<int>(0xE0E0E0E0u), u, sumi);
    }
    sum += q8Scale(b) * (sumi * scales[4 * i]);
  }
  return halfBitsToFloat(w.d) * sum;
}

template <typename Block, int Columns>
__global__ void __launch_bounds__(32, 1)
    kquantMmvqColumnsKernel(const Q8_1Block *__restrict__ activation,
                            const Block *__restrict__ packedWeights,
                            float *__restrict__ output, int64_t N, int64_t K) {
  constexpr int qi = MmvqColumnsTraits<Block>::qi;
  constexpr int vdr = MmvqColumnsTraits<Block>::vdr;
  constexpr int warp = 32;
  constexpr int blocksPerIter = vdr * warp / qi;
  const int tid = threadIdx.x;
  const int64_t row = blockIdx.x;
  const int64_t batch = blockIdx.y;
  const int blocksPerRow = static_cast<int>(K / kWeightBlockElements<Block>);
  const int64_t q8PerRow = K / kQ8BlockElements;
  const Block *weights = packedWeights + row * blocksPerRow;
  const Q8_1Block *y = activation + batch * Columns * q8PerRow;

  float sums[Columns] = {};
  for (int kbx = tid / (qi / vdr); kbx < blocksPerRow; kbx += blocksPerIter) {
    const int kby = kbx * (kWeightBlockElements<Block> / kQ8BlockElements);
    const int kqs = vdr * (tid % (qi / vdr));
#pragma unroll
    for (int j = 0; j < Columns; ++j)
      sums[j] += vecDotColumns(weights[kbx], y + j * q8PerRow + kby, kqs);
  }
#pragma unroll
  for (int j = 0; j < Columns; ++j)
    sums[j] = waveReduceSum(sums[j]);
  if (tid == 0) {
#pragma unroll
    for (int j = 0; j < Columns; ++j)
      output[(batch * Columns + j) * N + row] = sums[j];
  }
}

template <typename Block>
int launchMmvqColumns(void *stream, const Q8_1Block *activation,
                      const void *packedWeights, float *output, int64_t M,
                      int64_t N, int64_t K, int64_t batchCount) {
  if (N > std::numeric_limits<unsigned>::max() || batchCount > 65535)
    return -1;
  const dim3 grid(static_cast<unsigned>(N), static_cast<unsigned>(batchCount));
  const auto *weights = static_cast<const Block *>(packedWeights);
  auto *s = static_cast<hipStream_t>(stream);
  switch (M) {
#define HIP_KQUANT_COLUMNS(C)                                                  \
  case C:                                                                      \
    hipLaunchKernelGGL((kquantMmvqColumnsKernel<Block, C>), grid, dim3(32), 0, \
                       s, activation, weights, output, N, K);                  \
    break;
    HIP_KQUANT_COLUMNS(2)
    HIP_KQUANT_COLUMNS(3)
    HIP_KQUANT_COLUMNS(4)
    HIP_KQUANT_COLUMNS(5)
    HIP_KQUANT_COLUMNS(6)
    HIP_KQUANT_COLUMNS(7)
    HIP_KQUANT_COLUMNS(8)
#undef HIP_KQUANT_COLUMNS
  default:
    return -1;
  }
  return static_cast<int>(hipGetLastError());
}

template <typename GateBlock, typename UpBlock,
          float (*GateDot)(const GateBlock &, int, const int *, float, float),
          float (*UpDot)(const UpBlock &, int, const int *, float, float),
          int Lanes>
static __device__ __forceinline__ void
kquantMmvqSwiGluDevice(const Q8_1Block *activation,
                       const GateBlock *gateWeights, const UpBlock *upWeights,
                       float *output, int64_t N, int64_t K, int64_t taskCount,
                       int gluActivation, Q8Out q8) {
  const int lanes = Lanes ? Lanes : warpSize;
  const int lane = threadIdx.x % lanes;
  const int64_t task = static_cast<int64_t>(blockIdx.x) * (blockDim.x / lanes) +
                       threadIdx.x / lanes;
  if (task >= taskCount)
    return;

  const int64_t outputColumn = task % N;
  const int64_t activationRow = task / N;
  const int64_t activationBlocksPerRow = K / kQ8BlockElements;
  constexpr int64_t gateGroupsPerBlock = kQ8GroupsPerWeightBlock<GateBlock>;
  constexpr int64_t upGroupsPerBlock = kQ8GroupsPerWeightBlock<UpBlock>;
  const int64_t gateBlocksPerRow = K / kWeightBlockElements<GateBlock>;
  const int64_t upBlocksPerRow = K / kWeightBlockElements<UpBlock>;
  const Q8_1Block *activationData =
      activation + activationRow * activationBlocksPerRow;
  const GateBlock *gateWeightData =
      gateWeights + outputColumn * gateBlocksPerRow;
  const UpBlock *upWeightData = upWeights + outputColumn * upBlocksPerRow;

  float gateSum = 0.0f;
  float upSum = 0.0f;
  for (int64_t group = lane; group < activationBlocksPerRow; group += lanes) {
    const Q8_1Block &activationBlock = activationData[group];
    int activationWords[8];
    float activationScale;
    float activationSum;
    loadQ8_1(activationBlock, activationWords, activationScale, activationSum);
    gateSum += GateDot(gateWeightData[group / gateGroupsPerBlock],
                       group % gateGroupsPerBlock, activationWords,
                       activationScale, activationSum);
    upSum +=
        UpDot(upWeightData[group / upGroupsPerBlock], group % upGroupsPerBlock,
              activationWords, activationScale, activationSum);
  }
  gateSum = laneGroupSum<Lanes>(gateSum);
  upSum = laneGroupSum<Lanes>(upSum);
  if (lane == 0)
    output[activationRow * N + outputColumn] =
        kquant_gated_value(gateSum, upSum, gluActivation);
  if (q8.blocks)
    finishQ8<Lanes>(q8, output, activationRow * N + outputColumn, 1, lane);
}

template <typename GateBlock, typename UpBlock,
          float (*GateDot)(const GateBlock &, int, const int *, float, float),
          float (*UpDot)(const UpBlock &, int, const int *, float, float),
          int Lanes>
__global__ void kquantMmvqSwiGluKernel(const Q8_1Block *activation,
                                       const GateBlock *gateWeights,
                                       const UpBlock *upWeights, float *output,
                                       int64_t N, int64_t K, int64_t taskCount,
                                       int gluActivation, Q8Out q8) {
  kquantMmvqSwiGluDevice<GateBlock, UpBlock, GateDot, UpDot, Lanes>(
      activation, gateWeights, upWeights, output, N, K, taskCount,
      gluActivation, q8);
}

template <typename Block, int TileM>
__global__ void kquantMmvqTileKernel(const Q8_1Block *__restrict__ activation,
                                     const Block *__restrict__ packedWeights,
                                     float *__restrict__ output, int64_t M,
                                     int64_t N, int64_t K, int64_t mTiles,
                                     int64_t taskCount) {
  const int lane = threadIdx.x % warpSize;
  const int waveInBlock = threadIdx.x / warpSize;
  const int wavesPerBlock = blockDim.x / warpSize;
  const int64_t task =
      static_cast<int64_t>(blockIdx.x) * wavesPerBlock + waveInBlock;
  if (task >= taskCount) {
    return;
  }

  const int64_t outputColumn = task % N;
  const int64_t tileAndBatch = task / N;
  const int64_t mTile = tileAndBatch % mTiles;
  const int64_t batch = tileAndBatch / mTiles;
  const int64_t mBase = mTile * TileM;
  const int64_t remainingRows = M - mBase;
  const int validRows =
      static_cast<int>(remainingRows < TileM ? remainingRows : TileM);
  const int64_t activationBlocksPerRow = K / kQ8BlockElements;
  constexpr int64_t groupsPerWeightBlock = kQ8GroupsPerWeightBlock<Block>;
  const int64_t weightBlocksPerRow = K / kWeightBlockElements<Block>;
  const Q8_1Block *activationData =
      activation + (batch * M + mBase) * activationBlocksPerRow;
  const Block *weightData = packedWeights + outputColumn * weightBlocksPerRow;

  float sums[TileM] = {};
  for (int64_t group = lane; group < activationBlocksPerRow;
       group += warpSize) {
    accumulateQ8Tile<TileM>(
        weightData[group / groupsPerWeightBlock], group % groupsPerWeightBlock,
        activationData + group, activationBlocksPerRow, validRows, sums);
  }
#pragma unroll
  for (int row = 0; row < TileM; ++row) {
    sums[row] = waveReduceSum(sums[row]);
  }
  if (lane == 0) {
#pragma unroll
    for (int row = 0; row < TileM; ++row) {
      if (row < validRows) {
        output[((batch * M + mBase + row) * N) + outputColumn] = sums[row];
      }
    }
  }
}

bool positiveProductFits(int64_t lhs, int64_t rhs) {
  return lhs > 0 && rhs > 0 && lhs <= std::numeric_limits<int64_t>::max() / rhs;
}

int64_t formatBlockElements(int formatId) {
  switch (formatId) {
#define KQUANT_FORMAT_CASE(NAME, name, id, values, bytes, alignment)           \
  case id:                                                                     \
    return values;
    HIP_KQUANT_FORMATS(KQUANT_FORMAT_CASE)
#undef KQUANT_FORMAT_CASE
  default:
    return 0;
  }
}

/// A packed weight format with its Q8_1 product (the Dot every product kernel
/// takes).
template <typename BlockType, float (*DotFunction)(const BlockType &, int,
                                                   const int *, float, float)>
struct WeightFormat {
  using Block = BlockType;
  // A function, not a pointer constant: before C++17 (the Windows kernel
  // build) a pointer template argument must name a function.
  __device__ __forceinline__ static float Dot(const Block &weight, int group,
                                              const int *activationWords,
                                              float activationScale,
                                              float activationSum) {
    return DotFunction(weight, group, activationWords, activationScale,
                       activationSum);
  }
};

template <typename Block>
using ViewFormat = WeightFormat<Block, dotViewQ8_1<Block>>;

/// The status visitWeightFormat returns for a format with no kernel.
constexpr int kUnsupportedFormat = -2;

/// Calls visit(WeightFormat<...>{}) with `formatId`'s block and product.
/// `integerSum`: the activation is one row, whose Q8_1 sums are integers
/// (hip/kquant_abi.h); only the Q4_K and Q5_K products read the sums.
template <typename Visit>
int visitWeightFormat(int formatId, bool integerSum, Visit &&visit) {
  using namespace kquant_view;
  switch (formatId) {
  case HIP_KQUANT_FORMAT_Q4_K:
    return integerSum ? visit(WeightFormat<Q4KBlock, dotQ4KQ8_1IntegerSum>{})
                      : visit(WeightFormat<Q4KBlock, dotQ4KQ8_1>{});
  case HIP_KQUANT_FORMAT_Q5_K:
    return integerSum ? visit(WeightFormat<Q5KBlock, dotQ5KQ8_1IntegerSum>{})
                      : visit(WeightFormat<Q5KBlock, dotQ5KQ8_1>{});
  case HIP_KQUANT_FORMAT_Q6_K:
    return visit(WeightFormat<Q6KBlock, dotQ6KQ8_1>{});
  case HIP_KQUANT_FORMAT_Q8_0:
    return visit(ViewFormat<Q8ZeroBlock>{});
  case HIP_KQUANT_FORMAT_Q4_0:
    return visit(ViewFormat<Q4ZeroBlock>{});
  case HIP_KQUANT_FORMAT_Q4_1:
    return visit(ViewFormat<Q4OneBlock>{});
  case HIP_KQUANT_FORMAT_Q5_0:
    return visit(ViewFormat<Q5ZeroBlock>{});
  case HIP_KQUANT_FORMAT_Q5_1:
    return visit(ViewFormat<Q5OneBlock>{});
  case HIP_KQUANT_FORMAT_IQ4_NL:
    return visit(ViewFormat<Iq4NlBlock>{});
  case HIP_KQUANT_FORMAT_MXFP4:
    return visit(ViewFormat<Mxfp4Block>{});
  case HIP_KQUANT_FORMAT_Q2_K:
    return visit(ViewFormat<Q2KBlock>{});
  case HIP_KQUANT_FORMAT_Q3_K:
    return visit(ViewFormat<Q3KBlock>{});
  case HIP_KQUANT_FORMAT_IQ4_XS:
    return visit(ViewFormat<Iq4XsBlock>{});
  case HIP_KQUANT_FORMAT_IQ2_XXS:
    return visit(ViewFormat<Iq2XxsBlock>{});
  case HIP_KQUANT_FORMAT_IQ2_XS:
    return visit(ViewFormat<Iq2XsBlock>{});
  case HIP_KQUANT_FORMAT_IQ2_S:
    return visit(ViewFormat<Iq2SBlock>{});
  case HIP_KQUANT_FORMAT_IQ3_XXS:
    return visit(ViewFormat<Iq3XxsBlock>{});
  case HIP_KQUANT_FORMAT_IQ3_S:
    return visit(ViewFormat<Iq3SBlock>{});
  case HIP_KQUANT_FORMAT_IQ1_S:
    return visit(ViewFormat<Iq1SBlock>{});
  case HIP_KQUANT_FORMAT_IQ1_M:
    return visit(ViewFormat<Iq1MBlock>{});
  default:
    return kUnsupportedFormat;
  }
}

/// Calls visit(gate, up) for a pair the fused SwiGLU kernels read: one format
/// for both, or Q4_K with Q6_K (kquant::isSwiGluFormatPair in the compiler).
template <typename Visit>
int visitSwiGluFormats(int gateFormatId, int upFormatId, bool integerSum,
                       Visit &&visit) {
  if (gateFormatId == upFormatId)
    return visitWeightFormat(gateFormatId, integerSum, [&](auto format) {
      return visit(format, format);
    });
  const auto q4OrQ6 = [](int format) {
    return format == HIP_KQUANT_FORMAT_Q4_K || format == HIP_KQUANT_FORMAT_Q6_K;
  };
  if (!q4OrQ6(gateFormatId) || !q4OrQ6(upFormatId))
    return kUnsupportedFormat;
  using Q4K = WeightFormat<Q4KBlock, dotQ4KQ8_1>;
  using Q4KIntegerSum = WeightFormat<Q4KBlock, dotQ4KQ8_1IntegerSum>;
  using Q6K = WeightFormat<Q6KBlock, dotQ6KQ8_1>;
  if (gateFormatId == HIP_KQUANT_FORMAT_Q4_K)
    return integerSum ? visit(Q4KIntegerSum{}, Q6K{}) : visit(Q4K{}, Q6K{});
  return integerSum ? visit(Q6K{}, Q4KIntegerSum{}) : visit(Q6K{}, Q4K{});
}

#if !defined(HIP_EP_DEVICE_ONLY)
struct DeviceLaunchInfo {
  int waveSize;
  int defaultMmvqThreads;
};

constexpr bool isGfx1151(const char *architecture) {
  return architecture && architecture[0] == 'g' && architecture[1] == 'f' &&
         architecture[2] == 'x' && architecture[3] == '1' &&
         architecture[4] == '1' && architecture[5] == '5' &&
         architecture[6] == '1' &&
         (architecture[7] == '\0' || architecture[7] == ':');
}

constexpr int defaultMmvqThreads(const char *architecture) {
  return isGfx1151(architecture) ? kGfx1151MmvqThreads : kFallbackMmvqThreads;
}

static_assert(defaultMmvqThreads("gfx1151") == 32);
static_assert(defaultMmvqThreads("gfx1151:sramecc+:xnack-") == 32);
static_assert(defaultMmvqThreads("gfx11510") == 256);
static_assert(defaultMmvqThreads("gfx1100") == 256);

bool getDeviceLaunchInfo(DeviceLaunchInfo &info) {
  // Pack both values into one atomic entry so readers never observe a wave
  // size and architecture default from different devices or cache updates.
  static std::atomic<uint32_t> cache[kCachedDeviceCount]{};
  constexpr uint32_t waveMask = 0xffffU;

  int device = 0;
  if (hipGetDevice(&device) != hipSuccess || device < 0) {
    return false;
  }
  if (device < kCachedDeviceCount) {
    const uint32_t cached = cache[device].load(std::memory_order_acquire);
    if (cached != 0) {
      info.waveSize = static_cast<int>(cached & waveMask);
      info.defaultMmvqThreads = static_cast<int>(cached >> 16);
      return true;
    }
  }

  hipDeviceProp_t properties{};
  if (hipGetDeviceProperties(&properties, device) != hipSuccess) {
    return false;
  }
  info.waveSize = properties.warpSize;
  info.defaultMmvqThreads = defaultMmvqThreads(properties.gcnArchName);
  if (device < kCachedDeviceCount) {
    const uint32_t encoded =
        static_cast<uint32_t>(info.waveSize) |
        (static_cast<uint32_t>(info.defaultMmvqThreads) << 16);
    cache[device].store(encoded, std::memory_order_release);
  }
  return true;
}

int deviceWaveSize() {
  DeviceLaunchInfo info{};
  return getDeviceLaunchInfo(info) ? info.waveSize : -1;
}

int validatedMmvqThreads(int waveSize, int threads) {
  if (threads < waveSize || threads % waveSize != 0) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_kquant_matmul: thread count %d "
                 "must be at least the device wave size %d and divisible by "
                 "it\n",
                 threads, waveSize);
    return -1;
  }
  return threads;
}

// Runs Launch with the Lanes template argument for `lanes`.
template <typename Launch> int withMulMatIdLanes(int lanes, Launch &&launch) {
  switch (lanes) {
  case 8:
    return launch(std::integral_constant<int, 8>{});
  case 16:
    return launch(std::integral_constant<int, 16>{});
  default:
    return launch(std::integral_constant<int, 0>{});
  }
}

// withMulMatIdLanes, and for a routed product the narrower groups a row of
// few Q8_1 groups keeps busy (kquant_mmvq autotune's routed lanes).
template <typename Launch> int withRoutedLanes(int lanes, Launch &&launch) {
  switch (lanes) {
  case 2:
    return launch(std::integral_constant<int, 2>{});
  case 4:
    return launch(std::integral_constant<int, 4>{});
  default:
    return withMulMatIdLanes(lanes, launch);
  }
}

/// The grid of `taskCount` lane groups of `lanes` (0: a wave) in blocks of
/// `threads`, or 0 when it does not fit.
int64_t laneGroupGrid(int64_t taskCount, int threads, int lanes, int waveSize) {
  const int tasksPerBlock = threads / (lanes ? lanes : waveSize);
  const int64_t grid =
      taskCount / tasksPerBlock + (taskCount % tasksPerBlock != 0);
  return grid > static_cast<int64_t>(std::numeric_limits<unsigned>::max())
             ? 0
             : grid;
}

/// The lanes an output column takes and the threads a workgroup holds for a
/// decode product (autotune/kquant_mmvq: its table, else the heuristic); the
/// heuristic alone without a format.
KquantMmvqConfig mmvqLaunch(int kind, int formatId, int64_t N, int64_t K,
                            int64_t routes, const DeviceLaunchInfo &device) {
  const KquantMmvqRequest request{kind,
                                  formatId,
                                  static_cast<int>(N),
                                  static_cast<int>(K),
                                  static_cast<int>(routes),
                                  device.waveSize,
                                  device.defaultMmvqThreads};
  KquantMmvqConfig config{};
  if (formatId < 0 || N > std::numeric_limits<int>::max() ||
      K > std::numeric_limits<int>::max()) {
    hip_kquant_mmvq_autotune_heuristic(&request, &config);
    return config;
  }
  KquantMmvqResult result{};
  hip_kquant_mmvq_autotune_resolve(&request, &result);
  return result.config;
}

bool q8ScratchSize(int64_t M, int64_t K, int64_t batchCount, size_t &bytes) {
  const int64_t blocksPerRow = K / kQ8BlockElements;
  if (!positiveProductFits(M, K) || !positiveProductFits(M * K, batchCount) ||
      !positiveProductFits(M, batchCount) ||
      !positiveProductFits(M * batchCount, blocksPerRow)) {
    return false;
  }
  const uint64_t blockCount =
      static_cast<uint64_t>(M * batchCount * blocksPerRow);
  if (blockCount > std::numeric_limits<size_t>::max() / sizeof(Q8_1Block)) {
    return false;
  }
  bytes = static_cast<size_t>(blockCount) * sizeof(Q8_1Block);
  return true;
}

int launchQuantizeQ8_1(void *stream, const float *activation,
                       Q8_1Block *quantizedActivation, int64_t M, int64_t K,
                       int64_t batchCount, int waveSize, int sumMode) {
  const int wavesPerBlock = kThreads / waveSize;
  const int64_t activationBlockCount = batchCount * M * (K / kQ8BlockElements);
  const int64_t quantizeGrid = activationBlockCount / wavesPerBlock +
                               (activationBlockCount % wavesPerBlock != 0);
  if (quantizeGrid >
      static_cast<int64_t>(std::numeric_limits<unsigned>::max())) {
    std::fprintf(stderr, "[custom_kernels] hip_quantize_q8_1: grid "
                         "overflow\n");
    return -1;
  }
  const int effectiveSumMode =
      resolveQ8SumMode(sumMode, activationBlockCount / (K / kQ8BlockElements));
  hipLaunchKernelGGL(
      quantizeQ8_1Kernel, dim3(static_cast<unsigned>(quantizeGrid)),
      dim3(kThreads), 0, static_cast<hipStream_t>(stream), activation,
      quantizedActivation, activationBlockCount, effectiveSumMode);
  return static_cast<int>(hipGetLastError());
}

template <typename Block> bool packedWeightSizeFits(int64_t N, int64_t K) {
  constexpr int64_t blockElements = kWeightBlockElements<Block>;
  if (K <= 0 || K % blockElements != 0)
    return false;
  const int64_t blocksPerRow = K / blockElements;
  if (!positiveProductFits(N, blocksPerRow)) {
    return false;
  }
  const uint64_t blockCount = static_cast<uint64_t>(N * blocksPerRow);
  return blockCount <= std::numeric_limits<size_t>::max() / sizeof(Block);
}

bool packedWeightSizeFits(int formatId, int64_t N, int64_t K) {
  switch (formatId) {
#define KQUANT_FORMAT_CASE(NAME, name, id, values, bytes, alignment)           \
  case id:                                                                     \
    return packedWeightSizeFits<hip_kquant_##name##_block_t>(N, K);
    HIP_KQUANT_FORMATS(KQUANT_FORMAT_CASE)
#undef KQUANT_FORMAT_CASE
  default:
    return false;
  }
}

bool f32TensorSizesFit(int64_t M, int64_t N, int64_t K, int64_t batchCount) {
  if (!positiveProductFits(M, K) || !positiveProductFits(M * K, batchCount) ||
      !positiveProductFits(M, N) || !positiveProductFits(M * N, batchCount)) {
    return false;
  }
  const uint64_t activationElements = static_cast<uint64_t>(batchCount * M * K);
  const uint64_t outputElements = static_cast<uint64_t>(batchCount * M * N);
  const uint64_t maximumElements =
      std::numeric_limits<size_t>::max() / sizeof(float);
  return activationElements <= maximumElements &&
         outputElements <= maximumElements;
}

template <typename Block,
          float (*Dot)(const Block &, int, const int *, float, float)>
int launchMmvq(void *stream, const void *packedWeights, float *output,
               int64_t N, int64_t K, int64_t batchCount,
               const Q8_1Block *quantizedActivation,
               const DeviceLaunchInfo &device, int formatId, Q8Out q8 = {}) {
  constexpr int64_t blockElements = kWeightBlockElements<Block>;
  if (!positiveProductFits(batchCount, N) ||
      !positiveProductFits(N, K / blockElements)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul: shape product "
                         "overflow\n");
    return -1;
  }
  const KquantMmvqConfig config =
      mmvqLaunch(hipdnn_ep::kKquantMmvqDense, formatId, N, K, 1, device);
  const int64_t taskCount = batchCount * N;
  const int64_t grid =
      laneGroupGrid(taskCount, config.threads, config.lanes, device.waveSize);
  if (grid == 0 || validatedMmvqThreads(device.waveSize, config.threads) <= 0) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul: MMVQ grid "
                         "overflow\n");
    return -1;
  }
  return withMulMatIdLanes(config.lanes, [&](auto lanesConstant) {
    (void)hipGetLastError();
    hipLaunchKernelGGL(
        (kquantMmvqKernel<Block, Dot, decltype(lanesConstant)::value>),
        dim3(static_cast<unsigned>(grid)), dim3(config.threads), 0,
        static_cast<hipStream_t>(stream), quantizedActivation,
        static_cast<const Block *>(packedWeights), output, N, K, taskCount, q8);
    return static_cast<int>(hipGetLastError());
  });
}

template <typename GateBlock, typename UpBlock,
          float (*GateDot)(const GateBlock &, int, const int *, float, float),
          float (*UpDot)(const UpBlock &, int, const int *, float, float)>
int launchMmvqSwiGlu(void *stream, const void *quantizedActivation,
                     const void *gateWeights, const void *upWeights,
                     float *output, int64_t N, int64_t K, int64_t batchCount,
                     int activation, const DeviceLaunchInfo &device,
                     int gateFormatId, Q8Out q8 = {}) {
  constexpr int64_t gateBlockElements = kWeightBlockElements<GateBlock>;
  constexpr int64_t upBlockElements = kWeightBlockElements<UpBlock>;
  const KquantMmvqConfig config =
      mmvqLaunch(hipdnn_ep::kKquantMmvqDenseGlu, gateFormatId, N, K, 1, device);
  const int64_t taskCount = batchCount * N;
  if (validatedMmvqThreads(device.waveSize, config.threads) <= 0 ||
      !positiveProductFits(batchCount, N) || K <= 0 ||
      K % gateBlockElements != 0 || K % upBlockElements != 0 ||
      !positiveProductFits(N, K / gateBlockElements) ||
      !positiveProductFits(N, K / upBlockElements)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_swiglu_q8_1: invalid "
                         "launch geometry\n");
    return -1;
  }
  const int64_t grid =
      laneGroupGrid(taskCount, config.threads, config.lanes, device.waveSize);
  if (grid == 0) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_swiglu_q8_1: grid "
                         "overflow\n");
    return -1;
  }
  return withMulMatIdLanes(config.lanes, [&](auto lanesConstant) {
    (void)hipGetLastError();
    hipLaunchKernelGGL(
        (kquantMmvqSwiGluKernel<GateBlock, UpBlock, GateDot, UpDot,
                                decltype(lanesConstant)::value>),
        dim3(static_cast<unsigned>(grid)), dim3(config.threads), 0,
        static_cast<hipStream_t>(stream),
        static_cast<const Q8_1Block *>(quantizedActivation),
        static_cast<const GateBlock *>(gateWeights),
        static_cast<const UpBlock *>(upWeights), output, N, K, taskCount,
        activation, q8);
    return static_cast<int>(hipGetLastError());
  });
}

template <typename Block, int TileM>
int launchMmvqTile(void *stream, const void *packedWeights, float *output,
                   int64_t M, int64_t N, int64_t K, int64_t batchCount,
                   const Q8_1Block *quantizedActivation, int waveSize) {
  const int64_t mTiles = M / TileM + (M % TileM != 0);
  constexpr int64_t blockElements = kWeightBlockElements<Block>;
  if (!positiveProductFits(M, K) || !positiveProductFits(M * K, batchCount) ||
      !positiveProductFits(M, N) || !positiveProductFits(M * N, batchCount) ||
      !positiveProductFits(mTiles, N) ||
      !positiveProductFits(mTiles * N, batchCount) ||
      !positiveProductFits(N, K / blockElements)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul: Q8_1 tiled "
                         "shape product overflow\n");
    return -1;
  }

  const int wavesPerBlock = kThreads / waveSize;
  const int64_t taskCount = batchCount * mTiles * N;
  const int64_t matmulGrid =
      taskCount / wavesPerBlock + (taskCount % wavesPerBlock != 0);
  if (matmulGrid > static_cast<int64_t>(std::numeric_limits<unsigned>::max())) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul: Q8_1 tiled "
                         "matmul grid overflow\n");
    return -1;
  }
  hipLaunchKernelGGL((kquantMmvqTileKernel<Block, TileM>),
                     dim3(static_cast<unsigned>(matmulGrid)), dim3(kThreads), 0,
                     static_cast<hipStream_t>(stream), quantizedActivation,
                     static_cast<const Block *>(packedWeights), output, M, N, K,
                     mTiles, taskCount);
  return static_cast<int>(hipGetLastError());
}

template <typename Block>
int launchSelectedMmvqTile(int tileM, void *stream, const void *packedWeights,
                           float *output, int64_t M, int64_t N, int64_t K,
                           int64_t batchCount,
                           const Q8_1Block *quantizedActivation, int waveSize) {
  switch (tileM) {
  case 4:
    return launchMmvqTile<Block, 4>(stream, packedWeights, output, M, N, K,
                                    batchCount, quantizedActivation, waveSize);
  case 8:
    return launchMmvqTile<Block, 8>(stream, packedWeights, output, M, N, K,
                                    batchCount, quantizedActivation, waveSize);
  case 16:
    return launchMmvqTile<Block, 16>(stream, packedWeights, output, M, N, K,
                                     batchCount, quantizedActivation, waveSize);
  default:
    std::fprintf(stderr,
                 "[custom_kernels] hip_kquant_matmul: unsupported "
                 "Q8_1 row tile %d\n",
                 tileM);
    return -1;
  }
}

template <typename Block,
          float (*Dot)(const Block &, int, const int *, float, float)>
int launchPreparedQ8(void *stream, const Q8_1Block *quantizedActivation,
                     const void *packedWeights, float *output, int64_t M,
                     int64_t N, int64_t K, int64_t batchCount, int waveSize,
                     int defaultMmvqThreads, Q8Out q8 = {}, int formatId = -1) {
  if (M == 1) {
    // A lane group per output column (autotune/kquant_mmvq).
    return launchMmvq<Block, Dot>(
        stream, packedWeights, output, N, K, batchCount, quantizedActivation,
        DeviceLaunchInfo{waveSize, defaultMmvqThreads}, formatId, q8);
  }

  // Up to eight rows as llama.cpp's MMVQ reads them.
  if constexpr (kHasMmvqColumns<Block>) {
    if (M <= 8 && waveSize == 32)
      return launchMmvqColumns<Block>(stream, quantizedActivation,
                                      packedWeights, output, M, N, K,
                                      batchCount);
  }
  int selectedTile = 16;
  if (M <= 4)
    selectedTile = 4;
  else if (M <= 8 || std::is_same_v<Block, Q4KBlock>)
    selectedTile = 8;
  return launchSelectedMmvqTile<Block>(selectedTile, stream, packedWeights,
                                       output, M, N, K, batchCount,
                                       quantizedActivation, waveSize);
}

template <typename Block,
          float (*Dot)(const Block &, int, const int *, float, float)>
int launch(void *stream, const float *activation, const void *packedWeights,
           float *output, int64_t M, int64_t N, int64_t K, int64_t batchCount,
           int sumMode, void *q8Scratch, size_t q8ScratchBytes, int formatId) {
  if (reinterpret_cast<uintptr_t>(packedWeights) % alignof(Block) != 0) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul: packed weights "
                         "are not aligned for the selected format\n");
    return -1;
  }
  if (!packedWeightSizeFits<Block>(N, K)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul: packed weight "
                         "byte size overflow\n");
    return -1;
  }
  if (!f32TensorSizesFit(M, N, K, batchCount)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul: F32 tensor byte "
                         "size overflow\n");
    return -1;
  }
  size_t requiredBytes = 0;
  DeviceLaunchInfo deviceInfo{};
  if (!q8ScratchSize(M, K, batchCount, requiredBytes)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul: Q8_1 "
                         "scratch size overflow\n");
    return -1;
  }
  if (!q8Scratch ||
      reinterpret_cast<uintptr_t>(q8Scratch) % alignof(Q8_1Block) != 0 ||
      q8ScratchBytes < requiredBytes) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul: invalid Q8_1 "
                         "scratch buffer\n");
    return -1;
  }
  if (!getDeviceLaunchInfo(deviceInfo)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul: cannot "
                         "determine device wave size\n");
    return -1;
  }
  const int waveSize = deviceInfo.waveSize;
  if ((waveSize != 32 && waveSize != 64) || kThreads % waveSize != 0) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_kquant_matmul: Q8_1 path "
                 "does not support wave size %d\n",
                 waveSize);
    return -1;
  }
  const int quantizeStatus = launchQuantizeQ8_1(
      stream, activation, static_cast<Q8_1Block *>(q8Scratch), M, K, batchCount,
      waveSize, sumMode);
  if (quantizeStatus != 0)
    return quantizeStatus;
  // The format names the product's measured launch (autotune/kquant_mmvq).
  return launchPreparedQ8<Block, Dot>(
      stream, static_cast<const Q8_1Block *>(q8Scratch), packedWeights,
      output, M, N, K, batchCount, waveSize,
      deviceInfo.defaultMmvqThreads, /*q8=*/{}, formatId);
}

template <typename Block,
          float (*Dot)(const Block &, int, const int *, float, float)>
int launchPrepared(void *stream, const void *quantizedActivation,
                   const void *packedWeights, float *output, int64_t M,
                   int64_t N, int64_t K, int64_t batchCount, Q8Out q8 = {},
                   int formatId = -1) {
  if (reinterpret_cast<uintptr_t>(quantizedActivation) % alignof(Q8_1Block) !=
      0) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul_q8_1: prepared "
                         "activation is not Q8_1-aligned\n");
    return -1;
  }
  if (reinterpret_cast<uintptr_t>(packedWeights) % alignof(Block) != 0) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul_q8_1: packed "
                         "weights are not aligned for the selected format\n");
    return -1;
  }
  if (!packedWeightSizeFits<Block>(N, K) ||
      !f32TensorSizesFit(M, N, K, batchCount)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul_q8_1: tensor "
                         "byte size overflow\n");
    return -1;
  }
  size_t ignoredBytes = 0;
  if (!q8ScratchSize(M, K, batchCount, ignoredBytes)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul_q8_1: Q8_1 "
                         "byte size overflow\n");
    return -1;
  }

  DeviceLaunchInfo deviceInfo{};
  if (!getDeviceLaunchInfo(deviceInfo)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul_q8_1: cannot "
                         "determine device properties\n");
    return -1;
  }
  const int waveSize = deviceInfo.waveSize;
  if ((waveSize != 32 && waveSize != 64) || kThreads % waveSize != 0) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_kquant_matmul_q8_1: unsupported "
                 "wave size %d\n",
                 waveSize);
    return -1;
  }
  return launchPreparedQ8<Block, Dot>(
      stream, static_cast<const Q8_1Block *>(quantizedActivation),
      packedWeights, output, M, N, K, batchCount, waveSize,
      deviceInfo.defaultMmvqThreads, q8, formatId);
}
#endif

//===----------------------------------------------------------------------===//
// A mixture of experts' products (GGML's MUL_MAT_ID): each routed row of a
// token by the matrix of the expert its route chose, one output column a lane
// group. Expert ids out of range set the device error flag and a NaN output.
//===----------------------------------------------------------------------===//

/// The epilogue of the routed gate and up products: each expert's bias
/// [E, N] (GGML's ADD_ID; null when none), and the GLU (kquant_glu_value).
struct RoutedGlu {
  const float *gateBias;
  const float *upBias;
  float alpha;
  float beta;
  float limit;
  // GEGLU (GELU's tanh form) rather than SwiGLU.
  int gelu = 0;
  // A fused gate-up weight: each expert's matrix of `expertRows` rows (0: N),
  // the gate's from row `gateOffset`, the up's from `upOffset` - and alike
  // the columns of a product of that weight that moeGluKernel reads.
  int64_t expertRows = 0;
  int64_t gateOffset = 0;
  int64_t upOffset = 0;

  __device__ float value(float gate, float up) const {
    return gelu ? kquant_geglu_value(gate, up)
                : kquant_glu_value(gate, up, alpha, beta, limit);
  }
};

/// output [T, S, N]: route s of token t by expert ids[t, s]'s matrix, of
/// activation row (t, s % R), plus the expert's `bias` row when there is one.
template <typename Block,
          float (*Dot)(const Block &, int, const int *, float, float),
          int Lanes>
static __device__ __forceinline__ void kquantMulMatIdQ8Device(
    const Q8_1Block *__restrict__ activations,
    const Block *__restrict__ packedWeights,
    const int32_t *__restrict__ expertIds, const float *__restrict__ bias,
    float *__restrict__ output, int64_t activationRoutes,
    int64_t selectedExperts, int64_t expertCount, int64_t N, int64_t K,
    int64_t taskCount, int *deviceErrorFlag, Q8Out q8) {
  const int lanes = Lanes ? Lanes : warpSize;
  const int lane = threadIdx.x % lanes;
  const int64_t task = static_cast<int64_t>(blockIdx.x) * (blockDim.x / lanes) +
                       threadIdx.x / lanes;
  if (task >= taskCount)
    return;

  const int64_t outputColumn = task % N;
  const int64_t routeAndToken = task / N;
  const int64_t selectedRoute = routeAndToken % selectedExperts;
  const int64_t token = routeAndToken / selectedExperts;
  const int expert = expertIds[token * selectedExperts + selectedRoute];
  if (expert < 0 || expert >= expertCount) {
    if (lane == 0) {
      if (deviceErrorFlag)
        atomicCAS(deviceErrorFlag, 0, -1);
      output[task] = __int_as_float(0x7fc00000);
    }
    if (q8.blocks)
      finishQ8<Lanes>(q8, output, task, 1, lane);
    return;
  }

  const int64_t activationRoute = selectedRoute % activationRoutes;
  const int64_t activationBlocksPerRow = K / kQ8BlockElements;
  constexpr int64_t groupsPerWeightBlock = kQ8GroupsPerWeightBlock<Block>;
  const int64_t weightBlocksPerRow = K / kWeightBlockElements<Block>;
  const Q8_1Block *activation =
      activations +
      (token * activationRoutes + activationRoute) * activationBlocksPerRow;
  const Block *weight =
      packedWeights +
      (static_cast<int64_t>(expert) * N + outputColumn) * weightBlocksPerRow;

  float sum = 0.0f;
  for (int64_t group = lane; group < activationBlocksPerRow; group += lanes) {
    int activationWords[8];
    float activationScale;
    float activationSum;
    loadQ8_1(activation[group], activationWords, activationScale,
             activationSum);
    sum +=
        Dot(weight[group / groupsPerWeightBlock], group % groupsPerWeightBlock,
            activationWords, activationScale, activationSum);
  }
  sum = laneGroupSum<Lanes>(sum);
  if (lane == 0)
    output[task] =
        bias ? sum + bias[static_cast<int64_t>(expert) * N + outputColumn]
             : sum;
  if (q8.blocks)
    finishQ8<Lanes>(q8, output, task, 1, lane);
}

template <typename Block,
          float (*Dot)(const Block &, int, const int *, float, float),
          int Lanes>
__global__ void kquantMulMatIdQ8Kernel(
    const Q8_1Block *__restrict__ activations,
    const Block *__restrict__ packedWeights,
    const int32_t *__restrict__ expertIds, const float *__restrict__ bias,
    float *__restrict__ output, int64_t activationRoutes,
    int64_t selectedExperts, int64_t expertCount, int64_t N, int64_t K,
    int64_t taskCount, int *deviceErrorFlag, Q8Out q8) {
  kquantMulMatIdQ8Device<Block, Dot, Lanes>(
      activations, packedWeights, expertIds, bias, output, activationRoutes,
      selectedExperts, expertCount, N, K, taskCount, deviceErrorFlag, q8);
}

/// The gate and up products of each route, by its expert's two matrices,
/// and their GLU (`glu`): output [T, S, N]. `TileN` output columns a lane
/// group.
template <typename GateBlock, typename UpBlock,
          float (*GateDot)(const GateBlock &, int, const int *, float, float),
          float (*UpDot)(const UpBlock &, int, const int *, float, float),
          int TileN, int Lanes>
static __device__ __forceinline__ void kquantMulMatIdSwiGluQ8Device(
    const Q8_1Block *__restrict__ activations,
    const GateBlock *__restrict__ gateWeights,
    const UpBlock *__restrict__ upWeights,
    const int32_t *__restrict__ expertIds, float *__restrict__ output,
    RoutedGlu glu, int64_t activationRoutes, int64_t selectedExperts,
    int64_t expertCount, int64_t N, int64_t K, int64_t taskCount,
    int *deviceErrorFlag, Q8Out q8) {
  const int lanes = Lanes ? Lanes : warpSize;
  const int lane = threadIdx.x % lanes;
  const int64_t task = static_cast<int64_t>(blockIdx.x) * (blockDim.x / lanes) +
                       threadIdx.x / lanes;
  if (task >= taskCount)
    return;

  const int64_t outputTileCount = N / TileN + (N % TileN != 0);
  const int64_t outputTile = task % outputTileCount;
  const int64_t routeAndToken = task / outputTileCount;
  const int64_t selectedRoute = routeAndToken % selectedExperts;
  const int64_t token = routeAndToken / selectedExperts;
  const int64_t outputColumnBase = outputTile * TileN;
  float *routeOutput = output + (token * selectedExperts + selectedRoute) * N;
  // The tile's columns, for the Q8_1 blocks (N a multiple of 32 and of TileN:
  // a tile is within one block).
  const int64_t tileFirst =
      (token * selectedExperts + selectedRoute) * N + outputColumnBase;
  const int tileColumns =
      static_cast<int>(std::min<int64_t>(TileN, N - outputColumnBase));
  const int expert = expertIds[token * selectedExperts + selectedRoute];
  if (expert < 0 || expert >= expertCount) {
    if (lane == 0) {
      if (deviceErrorFlag)
        atomicCAS(deviceErrorFlag, 0, -1);
#pragma unroll
      for (int column = 0; column < TileN; ++column)
        if (outputColumnBase + column < N)
          routeOutput[outputColumnBase + column] = __int_as_float(0x7fc00000);
    }
    if (q8.blocks)
      finishQ8<Lanes>(q8, output, tileFirst, tileColumns, lane);
    return;
  }

  const int64_t activationRoute = selectedRoute % activationRoutes;
  const int64_t activationBlocksPerRow = K / kQ8BlockElements;
  constexpr int64_t gateGroupsPerBlock = kQ8GroupsPerWeightBlock<GateBlock>;
  constexpr int64_t upGroupsPerBlock = kQ8GroupsPerWeightBlock<UpBlock>;
  const int64_t gateBlocksPerRow = K / kWeightBlockElements<GateBlock>;
  const int64_t upBlocksPerRow = K / kWeightBlockElements<UpBlock>;
  const Q8_1Block *activation =
      activations +
      (token * activationRoutes + activationRoute) * activationBlocksPerRow;

  float gateSums[TileN] = {};
  float upSums[TileN] = {};
  for (int64_t group = lane; group < activationBlocksPerRow; group += lanes) {
    int activationWords[8];
    float activationScale;
    float activationSum;
    loadQ8_1(activation[group], activationWords, activationScale,
             activationSum);
#pragma unroll
    for (int column = 0; column < TileN; ++column) {
      const int64_t outputColumn = outputColumnBase + column;
      if (outputColumn < N) {
        const int64_t expertRow = static_cast<int64_t>(expert) *
                                      (glu.expertRows ? glu.expertRows : N) +
                                  outputColumn;
        const GateBlock *gate =
            gateWeights + (expertRow + glu.gateOffset) * gateBlocksPerRow;
        const UpBlock *up =
            upWeights + (expertRow + glu.upOffset) * upBlocksPerRow;
        gateSums[column] += GateDot(gate[group / gateGroupsPerBlock],
                                    group % gateGroupsPerBlock, activationWords,
                                    activationScale, activationSum);
        upSums[column] +=
            UpDot(up[group / upGroupsPerBlock], group % upGroupsPerBlock,
                  activationWords, activationScale, activationSum);
      }
    }
  }
#pragma unroll
  for (int column = 0; column < TileN; ++column) {
    gateSums[column] = laneGroupSum<Lanes>(gateSums[column]);
    upSums[column] = laneGroupSum<Lanes>(upSums[column]);
  }
  if (lane == 0) {
#pragma unroll
    for (int column = 0; column < TileN; ++column) {
      const int64_t outputColumn = outputColumnBase + column;
      if (outputColumn < N) {
        const int64_t biasIndex =
            static_cast<int64_t>(expert) * N + outputColumn;
        const float gateValue = glu.gateBias
                                    ? gateSums[column] + glu.gateBias[biasIndex]
                                    : gateSums[column];
        const float upValue = glu.upBias
                                  ? upSums[column] + glu.upBias[biasIndex]
                                  : upSums[column];
        routeOutput[outputColumn] = glu.value(gateValue, upValue);
      }
    }
  }
  if (q8.blocks)
    finishQ8<Lanes>(q8, output, tileFirst, tileColumns, lane);
}

template <typename GateBlock, typename UpBlock,
          float (*GateDot)(const GateBlock &, int, const int *, float, float),
          float (*UpDot)(const UpBlock &, int, const int *, float, float),
          int TileN, int Lanes>
__global__ void kquantMulMatIdSwiGluQ8Kernel(
    const Q8_1Block *__restrict__ activations,
    const GateBlock *__restrict__ gateWeights,
    const UpBlock *__restrict__ upWeights,
    const int32_t *__restrict__ expertIds, float *__restrict__ output,
    RoutedGlu glu, int64_t activationRoutes, int64_t selectedExperts,
    int64_t expertCount, int64_t N, int64_t K, int64_t taskCount,
    int *deviceErrorFlag, Q8Out q8) {
  kquantMulMatIdSwiGluQ8Device<GateBlock, UpBlock, GateDot, UpDot, TileN,
                               Lanes>(activations, gateWeights, upWeights,
                                      expertIds, output, glu, activationRoutes,
                                      selectedExperts, expertCount, N, K,
                                      taskCount, deviceErrorFlag, q8);
}

/// What the routes' weighted sum gets added
/// (hip.kquant_mul_mat_id_weighted_sum_q8_1's addend): `values` [T, N] times
/// the sigmoid of its token's `gate` when there is one, rounded as GGML's MUL
/// then ADD; nothing when null.
struct RoutedAddend {
  const float *values;
  const float *gate;
  // Or a shared expert's down projection, made by the weighted sum itself
  // (`values` null): Q8_1 `sharedActivation` [T, sharedK] by Q8_0
  // `sharedWeights` [N, sharedK], its value passed to addTo.
  const Q8_1Block *sharedActivation = nullptr;
  const kquant_view::Q8ZeroBlock *sharedWeights = nullptr;
  int64_t sharedK = 0;
  // Each route's weight times its expert's scale, when not null (an expert
  // output scale, GGML's MUL of the gathered scales and the weights).
  const float *expertScale = nullptr;

  __device__ float weight(const float *routeWeights, int64_t route,
                          int expert) const {
    return expertScale ? __fmul_rn(expertScale[expert], routeWeights[route])
                       : routeWeights[route];
  }

  __device__ float addTo(float sum, int64_t token, int64_t N, int64_t column,
                         float shared = 0.0f) const {
    if (!values && !sharedWeights)
      return sum;
    float value = sharedWeights ? shared : values[token * N + column];
    if (gate)
      value = __fmul_rn(value, 1.0f / (1.0f + expf(-gate[token])));
    return __fadd_rn(sum, value);
  }
};

/// Each token's routes by their experts' matrices, plus the expert's `bias`
/// row when there is one, each times its routing weight, added in route
/// order, then `addend`: output [T, N].
template <typename Block,
          float (*Dot)(const Block &, int, const int *, float, float),
          int TileN, int Lanes>
static __device__ __forceinline__ void kquantMulMatIdWeightedSumQ8Device(
    const Q8_1Block *__restrict__ activations,
    const Block *__restrict__ packedWeights,
    const int32_t *__restrict__ expertIds,
    const float *__restrict__ routeWeights, const float *__restrict__ bias,
    RoutedAddend addend, float *__restrict__ output, int64_t selectedExperts,
    int64_t expertCount, int64_t N, int64_t K, int64_t taskCount,
    int *deviceErrorFlag, Q8Out q8 = {}) {
  const int lanes = Lanes ? Lanes : warpSize;
  const int lane = threadIdx.x % lanes;
  const int64_t task = static_cast<int64_t>(blockIdx.x) * (blockDim.x / lanes) +
                       threadIdx.x / lanes;
  if (task >= taskCount)
    return;

  const int64_t outputTileCount = N / TileN + (N % TileN != 0);
  const int64_t outputTile = task % outputTileCount;
  const int64_t token = task / outputTileCount;
  const int64_t outputColumnBase = outputTile * TileN;
  const int64_t activationBlocksPerRow = K / kQ8BlockElements;
  constexpr int64_t groupsPerWeightBlock = kQ8GroupsPerWeightBlock<Block>;
  const int64_t weightBlocksPerRow = K / kWeightBlockElements<Block>;
  float weightedSums[TileN] = {};

  for (int64_t route = 0; route < selectedExperts; ++route) {
    const int expert = expertIds[token * selectedExperts + route];
    if (expert < 0 || expert >= expertCount) {
      if (lane == 0) {
        if (deviceErrorFlag)
          atomicCAS(deviceErrorFlag, 0, -1);
#pragma unroll
        for (int column = 0; column < TileN; ++column)
          if (outputColumnBase + column < N)
            output[token * N + outputColumnBase + column] =
                __int_as_float(0x7fc00000);
      }
      return;
    }

    const Q8_1Block *activation =
        activations +
        (token * selectedExperts + route) * activationBlocksPerRow;
    float sums[TileN] = {};
    for (int64_t group = lane; group < activationBlocksPerRow; group += lanes) {
      int activationWords[8];
      float activationScale;
      float activationSum;
      loadQ8_1(activation[group], activationWords, activationScale,
               activationSum);
#pragma unroll
      for (int column = 0; column < TileN; ++column) {
        const int64_t outputColumn = outputColumnBase + column;
        if (outputColumn < N) {
          const Block *weight =
              packedWeights +
              (static_cast<int64_t>(expert) * N + outputColumn) *
                  weightBlocksPerRow;
          sums[column] += Dot(weight[group / groupsPerWeightBlock],
                              group % groupsPerWeightBlock, activationWords,
                              activationScale, activationSum);
        }
      }
    }
#pragma unroll
    for (int column = 0; column < TileN; ++column)
      sums[column] = laneGroupSum<Lanes>(sums[column]);
    if (lane == 0) {
#pragma unroll
      for (int column = 0; column < TileN; ++column) {
        // GGML adds the bias, multiplies each route by its weight and adds
        // the routes in order, rounding each step: so does this.
        const int64_t outputColumn = outputColumnBase + column;
        const float projected =
            bias && outputColumn < N
                ? __fadd_rn(
                      sums[column],
                      bias[static_cast<int64_t>(expert) * N + outputColumn])
                : sums[column];
        const float weighted = __fmul_rn(
            projected, addend.weight(routeWeights,
                                     token * selectedExperts + route, expert));
        weightedSums[column] =
            route == 0 ? weighted : __fadd_rn(weightedSums[column], weighted);
      }
    }
  }
  // The shared expert's down projection of the tile's columns.
  float sharedSums[TileN] = {};
  if (addend.sharedWeights) {
    const int64_t sharedGroups = addend.sharedK / kQ8BlockElements;
    const Q8_1Block *sharedActivation =
        addend.sharedActivation + token * sharedGroups;
    for (int64_t group = lane; group < sharedGroups; group += lanes) {
      int activationWords[8];
      float activationScale;
      float activationSum;
      loadQ8_1(sharedActivation[group], activationWords, activationScale,
               activationSum);
#pragma unroll
      for (int column = 0; column < TileN; ++column)
        if (outputColumnBase + column < N)
          sharedSums[column] += dotViewQ8_1(
              addend.sharedWeights[(outputColumnBase + column) * sharedGroups +
                                   group],
              0, activationWords, activationScale, activationSum);
    }
#pragma unroll
    for (int column = 0; column < TileN; ++column)
      sharedSums[column] = laneGroupSum<Lanes>(sharedSums[column]);
  }
  if (lane == 0) {
#pragma unroll
    for (int column = 0; column < TileN; ++column)
      if (outputColumnBase + column < N)
        output[token * N + outputColumnBase + column] =
            addend.addTo(weightedSums[column], token, N,
                         outputColumnBase + column, sharedSums[column]);
  }
  if (q8.blocks) {
    const int tileCols =
        outputColumnBase + TileN <= N
            ? TileN
            : static_cast<int>(N - outputColumnBase);
    if (tileCols > 0)
      finishQ8<Lanes>(q8, output, token * N + outputColumnBase, tileCols, lane);
  }
}

template <typename Block,
          float (*Dot)(const Block &, int, const int *, float, float),
          int TileN, int Lanes>
__global__ void kquantMulMatIdWeightedSumQ8Kernel(
    const Q8_1Block *__restrict__ activations,
    const Block *__restrict__ packedWeights,
    const int32_t *__restrict__ expertIds,
    const float *__restrict__ routeWeights, const float *__restrict__ bias,
    RoutedAddend addend, float *__restrict__ output, int64_t selectedExperts,
    int64_t expertCount, int64_t N, int64_t K, int64_t taskCount,
    int *deviceErrorFlag) {
  kquantMulMatIdWeightedSumQ8Device<Block, Dot, TileN, Lanes>(
      activations, packedWeights, expertIds, routeWeights, bias, addend, output,
      selectedExperts, expertCount, N, K, taskCount, deviceErrorFlag);
}

static __device__ __forceinline__ void
gegluDevice(const float *__restrict__ gate, const float *__restrict__ up,
            float *__restrict__ output, int64_t count) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index < count)
    output[index] = kquant_geglu_value(gate[index], up[index]);
}

#if !defined(HIP_EP_DEVICE_ONLY)
/// The grid of `taskCount` lane groups of `lanes` (0: a wave) in blocks of
/// `threads`, or 0 (reported for `name`) when it does not fit.
int64_t laneGroupGrid(const char *name, int64_t taskCount, int threads,
                      int lanes, int waveSize) {
  const int tasksPerBlock = threads / (lanes ? lanes : waveSize);
  const int64_t grid =
      taskCount / tasksPerBlock + (taskCount % tasksPerBlock != 0);
  if (grid > static_cast<int64_t>(std::numeric_limits<unsigned>::max())) {
    std::fprintf(stderr, "[custom_kernels] %s: grid overflow\n", name);
    return 0;
  }
  return grid;
}

template <typename Block,
          float (*Dot)(const Block &, int, const int *, float, float)>
int launchMulMatIdQ8(void *stream, const void *quantizedActivations,
                     const void *packedWeights, const int32_t *expertIds,
                     const float *bias, float *output, int64_t tokenCount,
                     int64_t activationRoutes, int64_t selectedExperts,
                     int64_t expertCount, int64_t N, int64_t K,
                     int *deviceErrorFlag, const DeviceLaunchInfo &device,
                     int formatId, Q8Out q8 = {}) {
  const KquantMmvqConfig config = mmvqLaunch(
      hipdnn_ep::kKquantMmvqRouted, formatId, N, K, selectedExperts, device);
  const int threads = validatedMmvqThreads(device.waveSize, config.threads);
  if (threads <= 0)
    return -1;
  const int lanes = config.lanes;
  const int64_t taskCount = tokenCount * selectedExperts * N;
  const int64_t grid = laneGroupGrid("hip_kquant_mul_mat_id_q8_1", taskCount,
                                     threads, lanes, device.waveSize);
  if (grid == 0)
    return -1;
  return withRoutedLanes(lanes, [&](auto lanesConstant) {
    (void)hipGetLastError();
    hipLaunchKernelGGL(
        (kquantMulMatIdQ8Kernel<Block, Dot, decltype(lanesConstant)::value>),
        dim3(static_cast<unsigned>(grid)), dim3(threads), 0,
        static_cast<hipStream_t>(stream),
        static_cast<const Q8_1Block *>(quantizedActivations),
        static_cast<const Block *>(packedWeights), expertIds, bias, output,
        activationRoutes, selectedExperts, expertCount, N, K, taskCount,
        deviceErrorFlag, q8);
    return static_cast<int>(hipGetLastError());
  });
}

/// Many tokens (a prompt's) give each lane group two output columns, which
/// reads each activation block once for both.
bool useWideExpertOutputTile(int64_t tokenCount, int64_t N,
                             const DeviceLaunchInfo &device) {
  return tokenCount >= 128 && N >= 2 && device.waveSize == 32 &&
         device.defaultMmvqThreads == kGfx1151MmvqThreads;
}

template <typename GateBlock, typename UpBlock,
          float (*GateDot)(const GateBlock &, int, const int *, float, float),
          float (*UpDot)(const UpBlock &, int, const int *, float, float),
          int TileN>
int launchMulMatIdSwiGluQ8(void *stream, const void *quantizedActivations,
                           const void *gateWeights, const void *upWeights,
                           const int32_t *expertIds, float *output,
                           const RoutedGlu &glu, int64_t tokenCount,
                           int64_t activationRoutes, int64_t selectedExperts,
                           int64_t expertCount, int64_t N, int64_t K,
                           int *deviceErrorFlag, const DeviceLaunchInfo &device,
                           int gateFormatId, Q8Out q8 = {}) {
  // Wide output tiles keep whole waves and the default threads; single
  // columns split them (autotune/kquant_mmvq).
  const KquantMmvqConfig config =
      TileN == 1 ? mmvqLaunch(hipdnn_ep::kKquantMmvqRoutedGlu, gateFormatId, N,
                              K, selectedExperts, device)
                 : KquantMmvqConfig{0, device.defaultMmvqThreads};
  const int threads = validatedMmvqThreads(device.waveSize, config.threads);
  if (threads <= 0)
    return -1;
  const int lanes = config.lanes;
  const int64_t outputTileCount = N / TileN + (N % TileN != 0);
  const int64_t taskCount = tokenCount * selectedExperts * outputTileCount;
  const int64_t grid =
      laneGroupGrid("hip_kquant_mul_mat_id_swiglu_q8_1", taskCount, threads,
                    lanes, device.waveSize);
  if (grid == 0)
    return -1;
  const auto launch = [&](auto lanesConstant) {
    (void)hipGetLastError();
    hipLaunchKernelGGL(
        (kquantMulMatIdSwiGluQ8Kernel<GateBlock, UpBlock, GateDot, UpDot, TileN,
                                      decltype(lanesConstant)::value>),
        dim3(static_cast<unsigned>(grid)), dim3(threads), 0,
        static_cast<hipStream_t>(stream),
        static_cast<const Q8_1Block *>(quantizedActivations),
        static_cast<const GateBlock *>(gateWeights),
        static_cast<const UpBlock *>(upWeights), expertIds, output, glu,
        activationRoutes, selectedExperts, expertCount, N, K, taskCount,
        deviceErrorFlag, q8);
    return static_cast<int>(hipGetLastError());
  };
  if constexpr (TileN == 1)
    return withRoutedLanes(lanes, launch);
  else
    return launch(std::integral_constant<int, 0>{});
}

template <typename Block,
          float (*Dot)(const Block &, int, const int *, float, float),
          int TileN>
int launchMulMatIdWeightedSumQ8(
    void *stream, const void *quantizedActivations, const void *packedWeights,
    const int32_t *expertIds, const float *routeWeights, const float *bias,
    RoutedAddend addend, float *output, int64_t tokenCount,
    int64_t selectedExperts, int64_t expertCount, int64_t N, int64_t K,
    int *deviceErrorFlag, const DeviceLaunchInfo &device, int formatId) {
  const KquantMmvqConfig config =
      TileN == 1 ? mmvqLaunch(hipdnn_ep::kKquantMmvqRoutedSum, formatId, N, K,
                              selectedExperts, device)
                 : KquantMmvqConfig{0, device.defaultMmvqThreads};
  const int threads = validatedMmvqThreads(device.waveSize, config.threads);
  if (threads <= 0)
    return -1;
  const int lanes = config.lanes;
  const int64_t outputTileCount = N / TileN + (N % TileN != 0);
  const int64_t taskCount = tokenCount * outputTileCount;
  const int64_t grid =
      laneGroupGrid("hip_kquant_mul_mat_id_weighted_sum_q8_1", taskCount,
                    threads, lanes, device.waveSize);
  if (grid == 0)
    return -1;
  const auto launch = [&](auto lanesConstant) {
    (void)hipGetLastError();
    hipLaunchKernelGGL(
        (kquantMulMatIdWeightedSumQ8Kernel<Block, Dot, TileN,
                                           decltype(lanesConstant)::value>),
        dim3(static_cast<unsigned>(grid)), dim3(threads), 0,
        static_cast<hipStream_t>(stream),
        static_cast<const Q8_1Block *>(quantizedActivations),
        static_cast<const Block *>(packedWeights), expertIds, routeWeights,
        bias, addend, output, selectedExperts, expertCount, N, K, taskCount,
        deviceErrorFlag);
    return static_cast<int>(hipGetLastError());
  };
  if constexpr (TileN == 1)
    return withRoutedLanes(lanes, launch);
  else
    return launch(std::integral_constant<int, 0>{});
}

/// Whether `pointer` is aligned for `formatId`'s blocks.
bool alignedForFormat(const void *pointer, int formatId) {
  const uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
  switch (formatId) {
#define KQUANT_FORMAT_CASE(NAME, name, id, values, bytes, alignment)           \
  case id:                                                                     \
    return address % (alignment) == 0;
    HIP_KQUANT_FORMATS(KQUANT_FORMAT_CASE)
#undef KQUANT_FORMAT_CASE
  default:
    return false;
  }
}

/// What the routed entry points check of their operands: positive sizes
/// whose products fit, whole blocks along K, aligned tensors.
bool validRoutedShape(int64_t tokenCount, int64_t activationRoutes,
                      int64_t selectedExperts, int64_t expertCount, int64_t N,
                      int64_t K, int64_t blockElements) {
  return tokenCount > 0 && activationRoutes > 0 && selectedExperts > 0 &&
         expertCount > 0 && N > 0 && K > 0 && blockElements > 0 &&
         K % blockElements == 0 && selectedExperts % activationRoutes == 0 &&
         positiveProductFits(tokenCount, selectedExperts) &&
         positiveProductFits(tokenCount * selectedExperts, N) &&
         positiveProductFits(tokenCount * selectedExperts,
                             K / kQ8BlockElements) &&
         positiveProductFits(expertCount, N) &&
         positiveProductFits(expertCount * N, K / blockElements);
}

bool alignedRoutedTensors(const void *quantizedActivations,
                          const int32_t *expertIds, const float *output,
                          const void *deviceErrorFlag) {
  return reinterpret_cast<uintptr_t>(quantizedActivations) %
                 alignof(Q8_1Block) ==
             0 &&
         reinterpret_cast<uintptr_t>(expertIds) % alignof(int32_t) == 0 &&
         reinterpret_cast<uintptr_t>(output) % alignof(float) == 0 &&
         reinterpret_cast<uintptr_t>(deviceErrorFlag) % alignof(int) == 0;
}

/// Each token's routes [T, S, N], plus their experts' bias rows when there
/// are, times their routing weights, added in route order (GGML's): the
/// epilogue of the routed MMQ down projection. A thread takes V columns (N a
/// multiple of V, the rows aligned to V floats), its routes' reads issued
/// together.
template <int V>
__global__ void moeWeightedSumKernel(
    const float *__restrict__ projected, const int32_t *__restrict__ expertIds,
    const float *__restrict__ routeWeights, const float *__restrict__ bias,
    RoutedAddend addend, float *__restrict__ output, int64_t tokens,
    int64_t selectedExperts, int64_t N, int64_t expertCount,
    int *deviceErrorFlag) {
  using Vector = float __attribute__((ext_vector_type(V)));
  const int64_t index =
      (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) * V;
  if (index >= tokens * N)
    return;
  const int64_t token = index / N;
  const int64_t column = index % N;
  for (int64_t route = 0; route < selectedExperts; ++route) {
    const int expert = expertIds[token * selectedExperts + route];
    if (expert < 0 || expert >= expertCount) {
      atomicCAS(deviceErrorFlag, 0, -1);
#pragma unroll
      for (int v = 0; v < V; ++v)
        output[index + v] = __int_as_float(0x7fc00000);
      return;
    }
  }
  Vector weightedSum = {};
#pragma unroll 4
  for (int64_t route = 0; route < selectedExperts; ++route) {
    const int64_t row = token * selectedExperts + route;
    const int expert = expertIds[row];
    const Vector read =
        *reinterpret_cast<const Vector *>(projected + row * N + column);
    Vector biasRead = {};
    if (bias)
      biasRead = *reinterpret_cast<const Vector *>(
          bias + static_cast<int64_t>(expert) * N + column);
    const float weight = addend.weight(routeWeights, row, expert);
#pragma unroll
    for (int v = 0; v < V; ++v) {
      const float value = bias ? __fadd_rn(read[v], biasRead[v]) : read[v];
      const float weighted = __fmul_rn(value, weight);
      weightedSum[v] =
          route == 0 ? weighted : __fadd_rn(weightedSum[v], weighted);
    }
  }
  Vector result;
#pragma unroll
  for (int v = 0; v < V; ++v)
    result[v] = addend.addTo(weightedSum[v], token, N, column + v);
  *reinterpret_cast<Vector *>(output + index) = result;
}

/// The routed GLU of separately computed gate and up rows [rows, N], with
/// their experts' biases when there are, as the fused routed kernel ends:
/// the epilogue of the routed MMQ gate and up projections. `output` may be
/// `up`.
__global__ void moeGluKernel(const float *__restrict__ gate, const float *up,
                             float *output,
                             const int32_t *__restrict__ expertIds,
                             RoutedGlu glu, int64_t rows, int64_t N,
                             int64_t expertCount, int *deviceErrorFlag) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= rows * N)
    return;
  const int expert = expertIds[index / N];
  if (expert < 0 || expert >= expertCount) {
    atomicCAS(deviceErrorFlag, 0, -1);
    output[index] = __int_as_float(0x7fc00000);
    return;
  }
  const int64_t biasIndex = static_cast<int64_t>(expert) * N + index % N;
  // A fused product's row of expertRows columns, or the gate's and up's own.
  const int64_t stride = glu.expertRows ? glu.expertRows : N;
  const int64_t at = (index / N) * stride + index % N;
  const float gateRead = gate[at + glu.gateOffset];
  const float upRead = up[at + glu.upOffset];
  const float gateValue =
      glu.gateBias ? gateRead + glu.gateBias[biasIndex] : gateRead;
  const float upValue = glu.upBias ? upRead + glu.upBias[biasIndex] : upRead;
  output[index] = glu.value(gateValue, upValue);
}

/// GEGLU over `count` floats: a gated product's epilogue (SwiGLU's is
/// hip_swiglu's).
__global__ void gegluKernel(const float *__restrict__ gate, const float *up,
                            float *output, int64_t count) {
  gegluDevice(gate, up, output, count);
}

/// Each routed row [rows, N] plus its expert's bias row: the epilogue of a
/// routed MMQ product with a bias.
__global__ void moeBiasKernel(float *__restrict__ output,
                              const int32_t *__restrict__ expertIds,
                              const float *__restrict__ bias, int64_t rows,
                              int64_t N, int64_t expertCount,
                              int *deviceErrorFlag) {
  const int64_t index =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (index >= rows * N)
    return;
  const int expert = expertIds[index / N];
  if (expert < 0 || expert >= expertCount) {
    atomicCAS(deviceErrorFlag, 0, -1);
    output[index] = __int_as_float(0x7fc00000);
    return;
  }
  output[index] += bias[static_cast<int64_t>(expert) * N + index % N];
}
#endif

#if defined(HIP_EP_DEVICE_ONLY)
template <typename Block> struct NativeKQuantFormatTraits {
  using Fmt = ViewFormat<Block>;
  using FmtR1 = ViewFormat<Block>;
};
template <> struct NativeKQuantFormatTraits<Q4KBlock> {
  using Fmt = WeightFormat<Q4KBlock, dotQ4KQ8_1>;
  using FmtR1 = WeightFormat<Q4KBlock, dotQ4KQ8_1IntegerSum>;
};
template <> struct NativeKQuantFormatTraits<Q5KBlock> {
  using Fmt = WeightFormat<Q5KBlock, dotQ5KQ8_1>;
  using FmtR1 = WeightFormat<Q5KBlock, dotQ5KQ8_1IntegerSum>;
};
template <> struct NativeKQuantFormatTraits<Q6KBlock> {
  using Fmt = WeightFormat<Q6KBlock, dotQ6KQ8_1>;
  using FmtR1 = WeightFormat<Q6KBlock, dotQ6KQ8_1>;
};
#endif

} // namespace

#if defined(HIP_EP_DEVICE_ONLY)
extern "C" __global__
__launch_bounds__(kThreads) void hipep_native_quantize_q8_1(
    const float *__restrict__ activation, void *__restrict__ quantized,
    int64_t blockCount, int32_t sumMode) {
  quantizeQ8_1Device(activation, static_cast<Q8_1Block *>(quantized),
                     blockCount, sumMode);
}

extern "C" __global__
__launch_bounds__(kMaxNormThreads) void hipep_native_rms_norm_q8_1(
    const float *__restrict__ input, const float *__restrict__ gamma,
    void *__restrict__ quantized, int64_t gammaPeriod, int64_t groupWidth,
    float epsilon, int32_t sumMode) {
  rmsNormQuantizeQ8_1Device(input, nullptr, gamma, gammaPeriod,
                            static_cast<Q8_1Block *>(quantized), groupWidth,
                            epsilon, sumMode);
}

extern "C" __global__ __launch_bounds__(
    kThreads) void hipep_native_kquant_geglu_f32(const float *__restrict__ gate,
                                                 const float *__restrict__ up,
                                                 float *__restrict__ output,
                                                 int64_t count) {
  gegluDevice(gate, up, output, count);
}

#define HIPEP_DEFINE_KQUANT_MATMUL_NATIVE_ONE(SYM_TAG, BLOCK_T, DOT_FN)        \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mmvq_##SYM_TAG(                                      \
          const void *__restrict__ activation,                                 \
          const void *__restrict__ packedWeights, float *__restrict__ output,  \
          int64_t N, int64_t K, int64_t taskCount) {                           \
    kquantMmvqDevice<BLOCK_T, DOT_FN, 0>(                                      \
        static_cast<const Q8_1Block *>(activation),                            \
        static_cast<const BLOCK_T *>(packedWeights), output, N, K, taskCount,  \
        Q8Out{});                                                              \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_swiglu_##SYM_TAG(                                    \
          const void *__restrict__ activation,                                 \
          const void *__restrict__ gateWeights,                                \
          const void *__restrict__ upWeights, float *__restrict__ output,      \
          int64_t N, int64_t K, int64_t taskCount, int32_t gluActivation) {    \
    kquantMmvqSwiGluDevice<BLOCK_T, BLOCK_T, DOT_FN, DOT_FN, 0>(               \
        static_cast<const Q8_1Block *>(activation),                            \
        static_cast<const BLOCK_T *>(gateWeights),                             \
        static_cast<const BLOCK_T *>(upWeights), output, N, K, taskCount,      \
        gluActivation, Q8Out{});                                               \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mmvq_q8out_##SYM_TAG(                                \
          const void *__restrict__ activation,                                 \
          const void *__restrict__ packedWeights,                              \
          float *__restrict__ stageOut, unsigned *__restrict__ q8Counters,     \
          void *__restrict__ q8Out, int64_t N, int64_t K, int64_t taskCount,   \
          int32_t sumMode) {                                                   \
    Q8Out q8{static_cast<Q8_1Block *>(q8Out), q8Counters, 0, sumMode};         \
    kquantMmvqDevice<BLOCK_T, DOT_FN, 0>(                                      \
        static_cast<const Q8_1Block *>(activation),                            \
        static_cast<const BLOCK_T *>(packedWeights), stageOut, N, K,           \
        taskCount, q8);                                                        \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_swiglu_q8out_##SYM_TAG(                              \
          const void *__restrict__ activation,                                 \
          const void *__restrict__ gateWeights,                                \
          const void *__restrict__ upWeights, float *__restrict__ stageOut,    \
          unsigned *__restrict__ q8Counters, void *__restrict__ q8Out,         \
          int64_t N, int64_t K, int64_t taskCount, int32_t gluActivation,      \
          int32_t sumMode) {                                                   \
    Q8Out q8{static_cast<Q8_1Block *>(q8Out), q8Counters, 0, sumMode};         \
    kquantMmvqSwiGluDevice<BLOCK_T, BLOCK_T, DOT_FN, DOT_FN, 0>(               \
        static_cast<const Q8_1Block *>(activation),                            \
        static_cast<const BLOCK_T *>(gateWeights),                             \
        static_cast<const BLOCK_T *>(upWeights), stageOut, N, K, taskCount,    \
        gluActivation, q8);                                                    \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mmid_q8out_##SYM_TAG(                                \
          const void *__restrict__ activations,                                \
          const void *__restrict__ packedWeights,                              \
          const int32_t *__restrict__ expertIds, float *__restrict__ stageOut, \
          unsigned *__restrict__ q8Counters, void *__restrict__ q8Out,         \
          int64_t activationRoutes, int64_t selectedExperts,                   \
          int64_t expertCount, int64_t N, int64_t K, int64_t taskCount,        \
          int32_t sumMode) {                                                   \
    Q8Out q8{static_cast<Q8_1Block *>(q8Out), q8Counters, 0, sumMode};         \
    kquantMulMatIdQ8Device<BLOCK_T, DOT_FN, 0>(                                \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(packedWeights), expertIds, nullptr,       \
        stageOut, activationRoutes, selectedExperts, expertCount, N, K,        \
        taskCount, nullptr, q8);                                               \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mmid_q8out_##SYM_TAG##_l16(                          \
          const void *__restrict__ activations,                                \
          const void *__restrict__ packedWeights,                              \
          const int32_t *__restrict__ expertIds, float *__restrict__ stageOut, \
          unsigned *__restrict__ q8Counters, void *__restrict__ q8Out,         \
          int64_t activationRoutes, int64_t selectedExperts,                   \
          int64_t expertCount, int64_t N, int64_t K, int64_t taskCount,        \
          int32_t sumMode) {                                                   \
    Q8Out q8{static_cast<Q8_1Block *>(q8Out), q8Counters, 0, sumMode};         \
    kquantMulMatIdQ8Device<BLOCK_T, DOT_FN, 16>(                               \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(packedWeights), expertIds, nullptr,       \
        stageOut, activationRoutes, selectedExperts, expertCount, N, K,        \
        taskCount, nullptr, q8);                                               \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mmid_q8out_##SYM_TAG##_l8(                           \
          const void *__restrict__ activations,                                \
          const void *__restrict__ packedWeights,                              \
          const int32_t *__restrict__ expertIds, float *__restrict__ stageOut, \
          unsigned *__restrict__ q8Counters, void *__restrict__ q8Out,         \
          int64_t activationRoutes, int64_t selectedExperts,                   \
          int64_t expertCount, int64_t N, int64_t K, int64_t taskCount,        \
          int32_t sumMode) {                                                   \
    Q8Out q8{static_cast<Q8_1Block *>(q8Out), q8Counters, 0, sumMode};         \
    kquantMulMatIdQ8Device<BLOCK_T, DOT_FN, 8>(                                \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(packedWeights), expertIds, nullptr,       \
        stageOut, activationRoutes, selectedExperts, expertCount, N, K,        \
        taskCount, nullptr, q8);                                               \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mmid_swiglu_q8out_##SYM_TAG(                         \
          const void *__restrict__ activations,                                \
          const void *__restrict__ gateWeights,                                \
          const void *__restrict__ upWeights,                                  \
          const int32_t *__restrict__ expertIds, float *__restrict__ stageOut, \
          unsigned *__restrict__ q8Counters, void *__restrict__ q8Out,         \
          int64_t activationRoutes, int64_t selectedExperts,                   \
          int64_t expertCount, int64_t N, int64_t K, int64_t taskCount,        \
          float alpha, float beta, float limit, int32_t gelu,                  \
          int32_t sumMode) {                                                   \
    RoutedGlu glu{nullptr, nullptr, alpha, beta, limit, gelu, 0, 0, 0};        \
    Q8Out q8{static_cast<Q8_1Block *>(q8Out), q8Counters, 0, sumMode};         \
    kquantMulMatIdSwiGluQ8Device<BLOCK_T, BLOCK_T, DOT_FN, DOT_FN, 1, 0>(      \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(gateWeights),                             \
        static_cast<const BLOCK_T *>(upWeights), expertIds, stageOut, glu,     \
        activationRoutes, selectedExperts, expertCount, N, K, taskCount,       \
        nullptr, q8);                                                          \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mmid_swiglu_q8out_##SYM_TAG##_l16(                   \
          const void *__restrict__ activations,                                \
          const void *__restrict__ gateWeights,                                \
          const void *__restrict__ upWeights,                                  \
          const int32_t *__restrict__ expertIds, float *__restrict__ stageOut, \
          unsigned *__restrict__ q8Counters, void *__restrict__ q8Out,         \
          int64_t activationRoutes, int64_t selectedExperts,                   \
          int64_t expertCount, int64_t N, int64_t K, int64_t taskCount,        \
          float alpha, float beta, float limit, int32_t gelu,                  \
          int32_t sumMode) {                                                   \
    RoutedGlu glu{nullptr, nullptr, alpha, beta, limit, gelu, 0, 0, 0};        \
    Q8Out q8{static_cast<Q8_1Block *>(q8Out), q8Counters, 0, sumMode};         \
    kquantMulMatIdSwiGluQ8Device<BLOCK_T, BLOCK_T, DOT_FN, DOT_FN, 1, 16>(     \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(gateWeights),                             \
        static_cast<const BLOCK_T *>(upWeights), expertIds, stageOut, glu,     \
        activationRoutes, selectedExperts, expertCount, N, K, taskCount,       \
        nullptr, q8);                                                          \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mmid_swiglu_q8out_##SYM_TAG##_l8(                    \
          const void *__restrict__ activations,                                \
          const void *__restrict__ gateWeights,                                \
          const void *__restrict__ upWeights,                                  \
          const int32_t *__restrict__ expertIds, float *__restrict__ stageOut, \
          unsigned *__restrict__ q8Counters, void *__restrict__ q8Out,         \
          int64_t activationRoutes, int64_t selectedExperts,                   \
          int64_t expertCount, int64_t N, int64_t K, int64_t taskCount,        \
          float alpha, float beta, float limit, int32_t gelu,                  \
          int32_t sumMode) {                                                   \
    RoutedGlu glu{nullptr, nullptr, alpha, beta, limit, gelu, 0, 0, 0};        \
    Q8Out q8{static_cast<Q8_1Block *>(q8Out), q8Counters, 0, sumMode};         \
    kquantMulMatIdSwiGluQ8Device<BLOCK_T, BLOCK_T, DOT_FN, DOT_FN, 1, 8>(      \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(gateWeights),                             \
        static_cast<const BLOCK_T *>(upWeights), expertIds, stageOut, glu,     \
        activationRoutes, selectedExperts, expertCount, N, K, taskCount,       \
        nullptr, q8);                                                          \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mmid_wsum_q8out_##SYM_TAG(                           \
          const void *__restrict__ activations,                                \
          const void *__restrict__ packedWeights,                              \
          const int32_t *__restrict__ expertIds,                               \
          const float *__restrict__ routeWeights, float *__restrict__ stageOut,\
          unsigned *__restrict__ q8Counters, void *__restrict__ q8Out,         \
          int64_t selectedExperts, int64_t expertCount, int64_t N, int64_t K,  \
          int64_t taskCount, int32_t sumMode) {                                \
    RoutedAddend addend{nullptr, nullptr};                                     \
    Q8Out q8{static_cast<Q8_1Block *>(q8Out), q8Counters, 0, sumMode};         \
    kquantMulMatIdWeightedSumQ8Device<BLOCK_T, DOT_FN, 1, 0>(                  \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(packedWeights), expertIds, routeWeights,  \
        nullptr, addend, stageOut, selectedExperts, expertCount, N, K,         \
        taskCount, nullptr, q8);                                               \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mmid_wsum_q8out_##SYM_TAG##_l16(                     \
          const void *__restrict__ activations,                                \
          const void *__restrict__ packedWeights,                              \
          const int32_t *__restrict__ expertIds,                               \
          const float *__restrict__ routeWeights, float *__restrict__ stageOut,\
          unsigned *__restrict__ q8Counters, void *__restrict__ q8Out,         \
          int64_t selectedExperts, int64_t expertCount, int64_t N, int64_t K,  \
          int64_t taskCount, int32_t sumMode) {                                \
    RoutedAddend addend{nullptr, nullptr};                                     \
    Q8Out q8{static_cast<Q8_1Block *>(q8Out), q8Counters, 0, sumMode};         \
    kquantMulMatIdWeightedSumQ8Device<BLOCK_T, DOT_FN, 1, 16>(                 \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(packedWeights), expertIds, routeWeights,  \
        nullptr, addend, stageOut, selectedExperts, expertCount, N, K,         \
        taskCount, nullptr, q8);                                               \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mmid_wsum_q8out_##SYM_TAG##_l8(                      \
          const void *__restrict__ activations,                                \
          const void *__restrict__ packedWeights,                              \
          const int32_t *__restrict__ expertIds,                               \
          const float *__restrict__ routeWeights, float *__restrict__ stageOut,\
          unsigned *__restrict__ q8Counters, void *__restrict__ q8Out,         \
          int64_t selectedExperts, int64_t expertCount, int64_t N, int64_t K,  \
          int64_t taskCount, int32_t sumMode) {                                \
    RoutedAddend addend{nullptr, nullptr};                                     \
    Q8Out q8{static_cast<Q8_1Block *>(q8Out), q8Counters, 0, sumMode};         \
    kquantMulMatIdWeightedSumQ8Device<BLOCK_T, DOT_FN, 1, 8>(                  \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(packedWeights), expertIds, routeWeights,  \
        nullptr, addend, stageOut, selectedExperts, expertCount, N, K,         \
        taskCount, nullptr, q8);                                               \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mmvq_parts2_##SYM_TAG(                               \
          const void *__restrict__ activation, const void *__restrict__ w0,    \
          const void *__restrict__ w1, float *__restrict__ out1,               \
          float *__restrict__ out0, int64_t n0, int64_t n1, int64_t K) {       \
    const int lanes = warpSize;                                                \
    const int lane = threadIdx.x % lanes;                                      \
    const int64_t task =                                                       \
        static_cast<int64_t>(blockIdx.x) * (blockDim.x / lanes) +              \
        threadIdx.x / lanes;                                                   \
    if (task >= n0 + n1)                                                       \
      return;                                                                  \
    const bool first = task < n0;                                              \
    const int64_t col = first ? task : (task - n0);                            \
    const auto *act = static_cast<const Q8_1Block *>(activation);              \
    const auto *wb = static_cast<const BLOCK_T *>(first ? w0 : w1) +           \
                     col * (K / kWeightBlockElements<BLOCK_T>);                \
    const int64_t groups = K / kQ8BlockElements;                               \
    constexpr int64_t gpb = kQ8GroupsPerWeightBlock<BLOCK_T>;                  \
    float sum = 0.0f;                                                          \
    for (int64_t g = lane; g < groups; g += lanes) {                           \
      int words[8];                                                            \
      float aScale, aSum;                                                      \
      loadQ8_1(act[g], words, aScale, aSum);                                   \
      sum += DOT_FN(wb[g / gpb], g % gpb, words, aScale, aSum);                \
    }                                                                          \
    sum = laneGroupSum<0>(sum);                                                \
    if (lane == 0)                                                             \
      (first ? out0 : out1)[col] = sum;                                        \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mmvq_parts3_##SYM_TAG(                               \
          const void *__restrict__ activation, const void *__restrict__ w0,    \
          const void *__restrict__ w1, const void *__restrict__ w2,            \
          float *__restrict__ out1, float *__restrict__ out2,                  \
          float *__restrict__ out0, int64_t n0, int64_t n1, int64_t n2,        \
          int64_t K) {                                                         \
    const int lanes = warpSize;                                                \
    const int lane = threadIdx.x % lanes;                                      \
    const int64_t task =                                                       \
        static_cast<int64_t>(blockIdx.x) * (blockDim.x / lanes) +              \
        threadIdx.x / lanes;                                                   \
    if (task >= n0 + n1 + n2)                                                  \
      return;                                                                  \
    const int part = task < n0 ? 0 : (task < n0 + n1 ? 1 : 2);                 \
    const int64_t col =                                                        \
        part == 0 ? task : (part == 1 ? (task - n0) : (task - n0 - n1));       \
    const auto *act = static_cast<const Q8_1Block *>(activation);              \
    const auto *wb =                                                           \
        static_cast<const BLOCK_T *>(part == 0 ? w0 : (part == 1 ? w1 : w2)) + \
        col * (K / kWeightBlockElements<BLOCK_T>);                             \
    const int64_t groups = K / kQ8BlockElements;                               \
    constexpr int64_t gpb = kQ8GroupsPerWeightBlock<BLOCK_T>;                  \
    float sum = 0.0f;                                                          \
    for (int64_t g = lane; g < groups; g += lanes) {                           \
      int words[8];                                                            \
      float aScale, aSum;                                                      \
      loadQ8_1(act[g], words, aScale, aSum);                                   \
      sum += DOT_FN(wb[g / gpb], g % gpb, words, aScale, aSum);                \
    }                                                                          \
    sum = laneGroupSum<0>(sum);                                                \
    if (lane == 0)                                                             \
      (part == 0 ? out0 : (part == 1 ? out1 : out2))[col] = sum;               \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mul_mat_id_q8_1_##SYM_TAG(                           \
          const void *__restrict__ activations,                                \
          const void *__restrict__ packedWeights,                              \
          const int32_t *__restrict__ expertIds, float *__restrict__ output,   \
          int64_t activationRoutes, int64_t selectedExperts,                   \
          int64_t expertCount, int64_t N, int64_t K, int64_t taskCount) {      \
    kquantMulMatIdQ8Device<BLOCK_T, DOT_FN, 0>(                                \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(packedWeights), expertIds, nullptr,       \
        output, activationRoutes, selectedExperts, expertCount, N, K,          \
        taskCount, nullptr, Q8Out{});                                          \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mul_mat_id_q8_1_##SYM_TAG##_l16(                     \
          const void *__restrict__ activations,                                \
          const void *__restrict__ packedWeights,                              \
          const int32_t *__restrict__ expertIds, float *__restrict__ output,   \
          int64_t activationRoutes, int64_t selectedExperts,                   \
          int64_t expertCount, int64_t N, int64_t K, int64_t taskCount) {      \
    kquantMulMatIdQ8Device<BLOCK_T, DOT_FN, 16>(                               \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(packedWeights), expertIds, nullptr,       \
        output, activationRoutes, selectedExperts, expertCount, N, K,          \
        taskCount, nullptr, Q8Out{});                                          \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mul_mat_id_q8_1_##SYM_TAG##_l8(                      \
          const void *__restrict__ activations,                                \
          const void *__restrict__ packedWeights,                              \
          const int32_t *__restrict__ expertIds, float *__restrict__ output,   \
          int64_t activationRoutes, int64_t selectedExperts,                   \
          int64_t expertCount, int64_t N, int64_t K, int64_t taskCount) {      \
    kquantMulMatIdQ8Device<BLOCK_T, DOT_FN, 8>(                                \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(packedWeights), expertIds, nullptr,       \
        output, activationRoutes, selectedExperts, expertCount, N, K,          \
        taskCount, nullptr, Q8Out{});                                          \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mul_mat_id_swiglu_q8_1_##SYM_TAG(                    \
          const void *__restrict__ activations,                                \
          const void *__restrict__ gateWeights,                                \
          const void *__restrict__ upWeights,                                  \
          const int32_t *__restrict__ expertIds, float *__restrict__ output,   \
          int64_t activationRoutes, int64_t selectedExperts,                   \
          int64_t expertCount, int64_t N, int64_t K, int64_t taskCount,        \
          float alpha, float beta, float limit, int32_t gelu) {                \
    RoutedGlu glu{nullptr, nullptr, alpha, beta, limit, gelu, 0, 0, 0};        \
    kquantMulMatIdSwiGluQ8Device<BLOCK_T, BLOCK_T, DOT_FN, DOT_FN, 1, 0>(      \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(gateWeights),                             \
        static_cast<const BLOCK_T *>(upWeights), expertIds, output, glu,       \
        activationRoutes, selectedExperts, expertCount, N, K, taskCount,       \
        nullptr, Q8Out{});                                                     \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mul_mat_id_swiglu_q8_1_##SYM_TAG##_l16(              \
          const void *__restrict__ activations,                                \
          const void *__restrict__ gateWeights,                                \
          const void *__restrict__ upWeights,                                  \
          const int32_t *__restrict__ expertIds, float *__restrict__ output,   \
          int64_t activationRoutes, int64_t selectedExperts,                   \
          int64_t expertCount, int64_t N, int64_t K, int64_t taskCount,        \
          float alpha, float beta, float limit, int32_t gelu) {                \
    RoutedGlu glu{nullptr, nullptr, alpha, beta, limit, gelu, 0, 0, 0};        \
    kquantMulMatIdSwiGluQ8Device<BLOCK_T, BLOCK_T, DOT_FN, DOT_FN, 1, 16>(     \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(gateWeights),                             \
        static_cast<const BLOCK_T *>(upWeights), expertIds, output, glu,       \
        activationRoutes, selectedExperts, expertCount, N, K, taskCount,       \
        nullptr, Q8Out{});                                                     \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mul_mat_id_swiglu_q8_1_##SYM_TAG##_l8(               \
          const void *__restrict__ activations,                                \
          const void *__restrict__ gateWeights,                                \
          const void *__restrict__ upWeights,                                  \
          const int32_t *__restrict__ expertIds, float *__restrict__ output,   \
          int64_t activationRoutes, int64_t selectedExperts,                   \
          int64_t expertCount, int64_t N, int64_t K, int64_t taskCount,        \
          float alpha, float beta, float limit, int32_t gelu) {                \
    RoutedGlu glu{nullptr, nullptr, alpha, beta, limit, gelu, 0, 0, 0};        \
    kquantMulMatIdSwiGluQ8Device<BLOCK_T, BLOCK_T, DOT_FN, DOT_FN, 1, 8>(      \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(gateWeights),                             \
        static_cast<const BLOCK_T *>(upWeights), expertIds, output, glu,       \
        activationRoutes, selectedExperts, expertCount, N, K, taskCount,       \
        nullptr, Q8Out{});                                                     \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mul_mat_id_wsum_q8_1_##SYM_TAG(                      \
          const void *__restrict__ activations,                                \
          const void *__restrict__ packedWeights,                              \
          const int32_t *__restrict__ expertIds,                               \
          const float *__restrict__ routeWeights, float *__restrict__ output,  \
          int64_t selectedExperts, int64_t expertCount, int64_t N, int64_t K,  \
          int64_t taskCount) {                                                 \
    RoutedAddend addend{nullptr, nullptr};                                     \
    kquantMulMatIdWeightedSumQ8Device<BLOCK_T, DOT_FN, 1, 0>(                  \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(packedWeights), expertIds, routeWeights,  \
        nullptr, addend, output, selectedExperts, expertCount, N, K,           \
        taskCount, nullptr);                                                   \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mul_mat_id_wsum_q8_1_##SYM_TAG##_l16(                \
          const void *__restrict__ activations,                                \
          const void *__restrict__ packedWeights,                              \
          const int32_t *__restrict__ expertIds,                               \
          const float *__restrict__ routeWeights, float *__restrict__ output,  \
          int64_t selectedExperts, int64_t expertCount, int64_t N, int64_t K,  \
          int64_t taskCount) {                                                 \
    RoutedAddend addend{nullptr, nullptr};                                     \
    kquantMulMatIdWeightedSumQ8Device<BLOCK_T, DOT_FN, 1, 16>(                 \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(packedWeights), expertIds, routeWeights,  \
        nullptr, addend, output, selectedExperts, expertCount, N, K,           \
        taskCount, nullptr);                                                   \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kThreads) void                       \
      hipep_native_kquant_mul_mat_id_wsum_q8_1_##SYM_TAG##_l8(                 \
          const void *__restrict__ activations,                                \
          const void *__restrict__ packedWeights,                              \
          const int32_t *__restrict__ expertIds,                               \
          const float *__restrict__ routeWeights, float *__restrict__ output,  \
          int64_t selectedExperts, int64_t expertCount, int64_t N, int64_t K,  \
          int64_t taskCount) {                                                 \
    RoutedAddend addend{nullptr, nullptr};                                     \
    kquantMulMatIdWeightedSumQ8Device<BLOCK_T, DOT_FN, 1, 8>(                  \
        static_cast<const Q8_1Block *>(activations),                           \
        static_cast<const BLOCK_T *>(packedWeights), expertIds, routeWeights,  \
        nullptr, addend, output, selectedExperts, expertCount, N, K,           \
        taskCount, nullptr);                                                   \
  }

#define HIPEP_DEFINE_KQUANT_MATMUL_NATIVE_FMT(NAME, name, id, values, bytes,   \
                                              alignment)                       \
  HIPEP_DEFINE_KQUANT_MATMUL_NATIVE_ONE(                                       \
      name, hip_kquant_##name##_block_t,                                       \
      NativeKQuantFormatTraits<hip_kquant_##name##_block_t>::Fmt::Dot)

HIP_KQUANT_FORMATS(HIPEP_DEFINE_KQUANT_MATMUL_NATIVE_FMT)
#undef HIPEP_DEFINE_KQUANT_MATMUL_NATIVE_FMT

HIPEP_DEFINE_KQUANT_MATMUL_NATIVE_ONE(
    q4_k_r1, Q4KBlock, NativeKQuantFormatTraits<Q4KBlock>::FmtR1::Dot)
HIPEP_DEFINE_KQUANT_MATMUL_NATIVE_ONE(
    q5_k_r1, Q5KBlock, NativeKQuantFormatTraits<Q5KBlock>::FmtR1::Dot)
#undef HIPEP_DEFINE_KQUANT_MATMUL_NATIVE_ONE

extern "C" __global__
__launch_bounds__(kThreads) void hipep_native_kquant_swiglu_q4_k_q6_k(
    const void *__restrict__ activation, const void *__restrict__ gateWeights,
    const void *__restrict__ upWeights, float *__restrict__ output, int64_t N,
    int64_t K, int64_t taskCount, int32_t gluActivation) {
  kquantMmvqSwiGluDevice<Q4KBlock, Q6KBlock,
                         NativeKQuantFormatTraits<Q4KBlock>::Fmt::Dot,
                         NativeKQuantFormatTraits<Q6KBlock>::Fmt::Dot, 0>(
      static_cast<const Q8_1Block *>(activation),
      static_cast<const Q4KBlock *>(gateWeights),
      static_cast<const Q6KBlock *>(upWeights), output, N, K, taskCount,
      gluActivation, Q8Out{});
}

extern "C" __global__
__launch_bounds__(kThreads) void hipep_native_kquant_swiglu_q4_k_q6_k_r1(
    const void *__restrict__ activation, const void *__restrict__ gateWeights,
    const void *__restrict__ upWeights, float *__restrict__ output, int64_t N,
    int64_t K, int64_t taskCount, int32_t gluActivation) {
  kquantMmvqSwiGluDevice<Q4KBlock, Q6KBlock,
                         NativeKQuantFormatTraits<Q4KBlock>::FmtR1::Dot,
                         NativeKQuantFormatTraits<Q6KBlock>::Fmt::Dot, 0>(
      static_cast<const Q8_1Block *>(activation),
      static_cast<const Q4KBlock *>(gateWeights),
      static_cast<const Q6KBlock *>(upWeights), output, N, K, taskCount,
      gluActivation, Q8Out{});
}

extern "C" __global__
__launch_bounds__(kThreads) void hipep_native_kquant_swiglu_q6_k_q4_k(
    const void *__restrict__ activation, const void *__restrict__ gateWeights,
    const void *__restrict__ upWeights, float *__restrict__ output, int64_t N,
    int64_t K, int64_t taskCount, int32_t gluActivation) {
  kquantMmvqSwiGluDevice<Q6KBlock, Q4KBlock,
                         NativeKQuantFormatTraits<Q6KBlock>::Fmt::Dot,
                         NativeKQuantFormatTraits<Q4KBlock>::Fmt::Dot, 0>(
      static_cast<const Q8_1Block *>(activation),
      static_cast<const Q6KBlock *>(gateWeights),
      static_cast<const Q4KBlock *>(upWeights), output, N, K, taskCount,
      gluActivation, Q8Out{});
}

extern "C" __global__
__launch_bounds__(kThreads) void hipep_native_kquant_swiglu_q6_k_q4_k_r1(
    const void *__restrict__ activation, const void *__restrict__ gateWeights,
    const void *__restrict__ upWeights, float *__restrict__ output, int64_t N,
    int64_t K, int64_t taskCount, int32_t gluActivation) {
  kquantMmvqSwiGluDevice<Q6KBlock, Q4KBlock,
                         NativeKQuantFormatTraits<Q6KBlock>::Fmt::Dot,
                         NativeKQuantFormatTraits<Q4KBlock>::FmtR1::Dot, 0>(
      static_cast<const Q8_1Block *>(activation),
      static_cast<const Q6KBlock *>(gateWeights),
      static_cast<const Q4KBlock *>(upWeights), output, N, K, taskCount,
      gluActivation, Q8Out{});
}

// Wave-level MoE routing (32 lanes/row, 0 LDS, supports up to 512 experts, k <=
// 32).
template <bool WriteWeights, bool SigmoidBias>
static __device__ __forceinline__ void nativeMoeRouteDevice(
    const float *__restrict__ logitsBase, const float *__restrict__ bias,
    int32_t *__restrict__ outIds, float *__restrict__ outWeights, int32_t ne,
    int32_t k, int32_t useSoftmax, float floorVal, float scaleVal,
    int32_t flags) {
  constexpr int kEpl = 16; // 16 * 32 = 512 max experts
  const int token = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const float *logits = logitsBase + static_cast<int64_t>(token) * ne;

  float v[kEpl];
  float rawSig[kEpl];
  float maxLogit = -INFINITY;
#pragma unroll
  for (int j = 0; j < kEpl; ++j) {
    const int e = lane + 32 * j;
    if constexpr (SigmoidBias) {
      if (e < ne) {
        const float lv = logits[e];
        const float sig = 1.0f / (1.0f + expf(-lv));
        rawSig[j] = (sig == sig) ? sig : 0.0f;
        const float sc = sig + bias[e];
        v[j] = (sc == sc) ? sc : -INFINITY;
      } else {
        rawSig[j] = 0.0f;
        v[j] = -INFINITY;
      }
    } else {
      float lv = e < ne ? logits[e] : -INFINITY;
      lv = (lv == lv) ? lv : -INFINITY;
      v[j] = lv;
      rawSig[j] = 0.0f;
      maxLogit = fmaxf(maxLogit, lv);
    }
  }

  float expSum = 0.0f;
  float takenSentinel = -INFINITY;
  if constexpr (SigmoidBias) {
    takenSentinel = -INFINITY;
  } else {
    if (useSoftmax) {
      takenSentinel = -1.0f;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        maxLogit = fmaxf(maxLogit, __shfl_xor(maxLogit, off));
#pragma unroll
      for (int j = 0; j < kEpl; ++j) {
        const float ev = expf(v[j] - maxLogit);
        v[j] = (lane + 32 * j) < ne ? ((ev == ev) ? ev : 0.0f) : -1.0f;
        expSum += fmaxf(v[j], 0.0f);
      }
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        expSum += __shfl_xor(expSum, off);
    } else {
#pragma unroll
      for (int j = 0; j < kEpl; ++j)
        if ((lane + 32 * j) < ne && (isnan(v[j]) || v[j] == -INFINITY))
          v[j] = -3.402823466e+38f;
    }
  }

  float myW = 0.0f, wTotal = 0.0f;
  int myIdx = 0;
  const float initBest = (!SigmoidBias && useSoftmax) ? -2.0f : -INFINITY;
  for (int i = 0; i < k; ++i) {
    float bv = initBest;
    int bi = ne;
    float bSig = 0.0f;
#pragma unroll
    for (int j = 0; j < kEpl; ++j) {
      if (v[j] > bv) {
        bv = v[j];
        bi = lane + 32 * j;
        if constexpr (SigmoidBias)
          bSig = rawSig[j];
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(bv, off);
      const int oi = __shfl_xor(bi, off);
      float oSig = 0.0f;
      if constexpr (SigmoidBias)
        oSig = __shfl_xor(bSig, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
        if constexpr (SigmoidBias)
          bSig = oSig;
      }
    }
#pragma unroll
    for (int j = 0; j < kEpl; ++j)
      if (bi == lane + 32 * j)
        v[j] = takenSentinel;

    float wi = 0.0f;
    if constexpr (SigmoidBias)
      wi = bSig;
    else
      wi = useSoftmax ? (bv / expSum) : bv;
    wTotal += wi;
    if (lane == i) {
      myW = wi;
      myIdx = bi;
    }
  }

  if constexpr (!WriteWeights) {
    if (lane < k)
      outIds[static_cast<int64_t>(token) * k + lane] = myIdx;
  } else {
    float w = myW;
    const bool additiveFloor = (flags & 1) != 0;
    const bool delayedSoftmax = (flags & 2) != 0;
    if (floorVal > 0.0f)
      w /= additiveFloor ? (wTotal + floorVal) : fmaxf(wTotal, floorVal);
    if (delayedSoftmax) {
      const float top = __shfl(myW, 0);
      const float e = lane < k ? expf(myW - top) : 0.0f;
      float sum = e;
#pragma unroll
      for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_xor(sum, off);
      w = e / sum;
    }
    if (lane < k) {
      if (outIds)
        outIds[static_cast<int64_t>(token) * k + lane] = myIdx;
      outWeights[static_cast<int64_t>(token) * k + lane] = w * scaleVal;
    }
  }
}

template <typename B0, typename B1, typename B2,
          float (*Dot0)(const B0 &, int, const int *, float, float),
          float (*Dot1)(const B1 &, int, const int *, float, float),
          float (*Dot2)(const B2 &, int, const int *, float, float)>
static __device__ __forceinline__ void kquantMmvqParts3MixedDevice(
    const Q8_1Block *__restrict__ act, const void *__restrict__ w0,
    const void *__restrict__ w1, const void *__restrict__ w2,
    float *__restrict__ out1, float *__restrict__ out2,
    float *__restrict__ out0, int64_t n0, int64_t n1, int64_t n2, int64_t K) {
  const int lanes = warpSize;
  const int lane = threadIdx.x % lanes;
  const int64_t task =
      static_cast<int64_t>(blockIdx.x) * (blockDim.x / lanes) +
      threadIdx.x / lanes;
  if (task >= n0 + n1 + n2)
    return;
  const int part = task < n0 ? 0 : (task < n0 + n1 ? 1 : 2);
  const int64_t col =
      part == 0 ? task : (part == 1 ? (task - n0) : (task - n0 - n1));
  const int64_t groups = K / kQ8BlockElements;
  float sum = 0.0f;
  if (part == 0) {
    constexpr int64_t gpb = kQ8GroupsPerWeightBlock<B0>;
    const auto *wb =
        static_cast<const B0 *>(w0) + col * (K / kWeightBlockElements<B0>);
    for (int64_t g = lane; g < groups; g += lanes) {
      int words[8];
      float aScale, aSum;
      loadQ8_1(act[g], words, aScale, aSum);
      sum += Dot0(wb[g / gpb], g % gpb, words, aScale, aSum);
    }
    sum = laneGroupSum<0>(sum);
    if (lane == 0)
      out0[col] = sum;
  } else if (part == 1) {
    constexpr int64_t gpb = kQ8GroupsPerWeightBlock<B1>;
    const auto *wb =
        static_cast<const B1 *>(w1) + col * (K / kWeightBlockElements<B1>);
    for (int64_t g = lane; g < groups; g += lanes) {
      int words[8];
      float aScale, aSum;
      loadQ8_1(act[g], words, aScale, aSum);
      sum += Dot1(wb[g / gpb], g % gpb, words, aScale, aSum);
    }
    sum = laneGroupSum<0>(sum);
    if (lane == 0)
      out1[col] = sum;
  } else {
    constexpr int64_t gpb = kQ8GroupsPerWeightBlock<B2>;
    const auto *wb =
        static_cast<const B2 *>(w2) + col * (K / kWeightBlockElements<B2>);
    for (int64_t g = lane; g < groups; g += lanes) {
      int words[8];
      float aScale, aSum;
      loadQ8_1(act[g], words, aScale, aSum);
      sum += Dot2(wb[g / gpb], g % gpb, words, aScale, aSum);
    }
    sum = laneGroupSum<0>(sum);
    if (lane == 0)
      out2[col] = sum;
  }
}

extern "C" __global__ __launch_bounds__(kThreads) void
hipep_native_kquant_mmvq_parts3_q2_k_q2_k_q4_k(
    const void *__restrict__ activation, const void *__restrict__ w0,
    const void *__restrict__ w1, const void *__restrict__ w2,
    float *__restrict__ out1, float *__restrict__ out2,
    float *__restrict__ out0, int64_t n0, int64_t n1, int64_t n2, int64_t K) {
  using Q2K = hip_kquant_q2_k_block_t;
  kquantMmvqParts3MixedDevice<Q2K, Q2K, Q4KBlock,
                              NativeKQuantFormatTraits<Q2K>::Fmt::Dot,
                              NativeKQuantFormatTraits<Q2K>::Fmt::Dot,
                              NativeKQuantFormatTraits<Q4KBlock>::FmtR1::Dot>(
      static_cast<const Q8_1Block *>(activation), w0, w1, w2, out1, out2, out0,
      n0, n1, n2, K);
}

extern "C" __global__ __launch_bounds__(kThreads) void
hipep_native_kquant_mmvq_parts3_q3_k_q3_k_q4_k(
    const void *__restrict__ activation, const void *__restrict__ w0,
    const void *__restrict__ w1, const void *__restrict__ w2,
    float *__restrict__ out1, float *__restrict__ out2,
    float *__restrict__ out0, int64_t n0, int64_t n1, int64_t n2, int64_t K) {
  using Q3K = hip_kquant_q3_k_block_t;
  kquantMmvqParts3MixedDevice<Q3K, Q3K, Q4KBlock,
                              NativeKQuantFormatTraits<Q3K>::Fmt::Dot,
                              NativeKQuantFormatTraits<Q3K>::Fmt::Dot,
                              NativeKQuantFormatTraits<Q4KBlock>::FmtR1::Dot>(
      static_cast<const Q8_1Block *>(activation), w0, w1, w2, out1, out2, out0,
      n0, n1, n2, K);
}

extern "C" __global__ __launch_bounds__(kThreads) void
hipep_native_kquant_mmvq_parts3_q4_k_q4_k_q6_k(
    const void *__restrict__ activation, const void *__restrict__ w0,
    const void *__restrict__ w1, const void *__restrict__ w2,
    float *__restrict__ out1, float *__restrict__ out2,
    float *__restrict__ out0, int64_t n0, int64_t n1, int64_t n2, int64_t K) {
  kquantMmvqParts3MixedDevice<Q4KBlock, Q4KBlock, Q6KBlock,
                              NativeKQuantFormatTraits<Q4KBlock>::FmtR1::Dot,
                              NativeKQuantFormatTraits<Q4KBlock>::FmtR1::Dot,
                              NativeKQuantFormatTraits<Q6KBlock>::Fmt::Dot>(
      static_cast<const Q8_1Block *>(activation), w0, w1, w2, out1, out2, out0,
      n0, n1, n2, K);
}

extern "C" __global__ __launch_bounds__(32) void hipep_native_moe_route_fused(
    const float *__restrict__ logits, float *__restrict__ weights,
    int32_t *__restrict__ expertIds, int32_t numExperts, int32_t k,
    int32_t useSoftmax, float floorVal, float scaleVal, int32_t flags) {
  nativeMoeRouteDevice<true, false>(logits, nullptr, expertIds, weights,
                                    numExperts, k, useSoftmax, floorVal,
                                    scaleVal, flags);
}

extern "C" __global__ __launch_bounds__(32) void
hipep_native_moe_route_sigmoid_fused(
    const float *__restrict__ logits, const float *__restrict__ bias,
    float *__restrict__ weights, int32_t *__restrict__ expertIds,
    int32_t numExperts, int32_t k, float floorVal, float scaleVal,
    int32_t flags) {
  nativeMoeRouteDevice<true, true>(logits, bias, expertIds, weights, numExperts,
                                   k, 0, floorVal, scaleVal, flags);
}

extern "C" __global__ __launch_bounds__(32) void hipep_native_moe_route_ids(
    const float *__restrict__ logits, int32_t *__restrict__ expertIds,
    int32_t numExperts, int32_t k, int32_t useSoftmax) {
  nativeMoeRouteDevice<false, false>(logits, nullptr, expertIds, nullptr,
                                     numExperts, k, useSoftmax, 0.0f, 1.0f, 0);
}

extern "C" __global__ __launch_bounds__(32) void hipep_native_moe_route_weights(
    const float *__restrict__ logits, float *__restrict__ weights,
    int32_t numExperts, int32_t k, int32_t useSoftmax, float floorVal,
    float scaleVal, int32_t flags) {
  nativeMoeRouteDevice<true, false>(logits, nullptr, nullptr, weights,
                                    numExperts, k, useSoftmax, floorVal,
                                    scaleVal, flags);
}

extern "C" __global__
__launch_bounds__(32) void hipep_native_moe_route_sigmoid_ids(
    const float *__restrict__ logits, const float *__restrict__ bias,
    int32_t *__restrict__ expertIds, int32_t numExperts, int32_t k) {
  nativeMoeRouteDevice<false, true>(logits, bias, expertIds, nullptr,
                                    numExperts, k, 0, 0.0f, 1.0f, 0);
}

extern "C" __global__
__launch_bounds__(32) void hipep_native_moe_route_sigmoid_weights(
    const float *__restrict__ logits, const float *__restrict__ bias,
    float *__restrict__ weights, int32_t numExperts, int32_t k, float floorVal,
    float scaleVal, int32_t flags) {
  nativeMoeRouteDevice<true, true>(logits, bias, nullptr, weights, numExperts,
                                   k, 0, floorVal, scaleVal, flags);
}
#endif

#if !defined(HIP_EP_DEVICE_ONLY)
extern "C" int hip_quantize_q8_1(void *stream, const float *activation,
                                 void *quantizedActivation, int64_t M,
                                 int64_t K, int64_t batchCount) {
  if (!activation || !quantizedActivation) {
    std::fprintf(stderr, "[custom_kernels] hip_quantize_q8_1: null tensor\n");
    return -1;
  }
  int64_t totalRows = 0;
  if (!validRowCount(M, batchCount, totalRows) || K <= 0 ||
      K % kQ8BlockElements != 0) {
    std::fprintf(stderr, "[custom_kernels] hip_quantize_q8_1: dimensions must "
                         "be positive and K must be divisible by 32\n");
    return -1;
  }
  if (reinterpret_cast<uintptr_t>(quantizedActivation) % alignof(Q8_1Block) !=
      0) {
    std::fprintf(stderr, "[custom_kernels] hip_quantize_q8_1: output is not "
                         "Q8_1-aligned\n");
    return -1;
  }
  size_t ignoredBytes = 0;
  if (!q8ScratchSize(M, K, batchCount, ignoredBytes)) {
    std::fprintf(stderr, "[custom_kernels] hip_quantize_q8_1: Q8_1 byte size "
                         "overflow\n");
    return -1;
  }
  const int waveSize = deviceWaveSize();
  if ((waveSize != 32 && waveSize != 64) || kThreads % waveSize != 0) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_quantize_q8_1: unsupported wave "
                 "size %d\n",
                 waveSize);
    return -1;
  }
  return launchQuantizeQ8_1(stream, activation,
                            static_cast<Q8_1Block *>(quantizedActivation), M, K,
                            batchCount, waveSize, kSumIntegerForOneRow);
}

extern "C" int hip_quantize_q8_1_row_scaled(
    void *stream, const float *activation, void *quantizedActivation,
    float *scales, int64_t rows, int64_t K, float amaxScale, float logScale,
    float exponentMin, float exponentMax, float expScale,
    const float *multipliers) {
  if (!activation || !quantizedActivation || !scales) {
    std::fprintf(
        stderr, "[custom_kernels] hip_quantize_q8_1_row_scaled: null tensor\n");
    return -1;
  }
  int64_t totalRows = 0;
  if (!validRowCount(rows, 1, totalRows) || K <= 0 ||
      K % kQ8BlockElements != 0 ||
      rows > static_cast<int64_t>(std::numeric_limits<unsigned>::max())) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_quantize_q8_1_row_scaled: dimensions "
                 "must be positive and K must be divisible by 32\n");
    return -1;
  }
  if (reinterpret_cast<uintptr_t>(quantizedActivation) % alignof(Q8_1Block) !=
      0) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_quantize_q8_1_row_scaled: output is "
                 "not Q8_1-aligned\n");
    return -1;
  }
  size_t ignoredBytes = 0;
  if (!q8ScratchSize(rows, K, 1, ignoredBytes)) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_quantize_q8_1_row_scaled: Q8_1 byte "
                 "size overflow\n");
    return -1;
  }
  const int waveSize = deviceWaveSize();
  if ((waveSize != 32 && waveSize != 64) || kThreads % waveSize != 0) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_quantize_q8_1_row_scaled: unsupported "
                 "wave size %d\n",
                 waveSize);
    return -1;
  }
  const RowScale rowScale{amaxScale, logScale, exponentMin, exponentMax,
                          expScale};
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      quantizeQ8_1RowScaledKernel, dim3(static_cast<unsigned>(rows)),
      dim3(kThreads), 0, static_cast<hipStream_t>(stream), activation,
      static_cast<Q8_1Block *>(quantizedActivation), scales, multipliers, K,
      resolveQ8SumMode(kSumIntegerForOneRow, rows), rowScale);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hip_quantize_q8_1_prologue(void *stream, const float *activation,
                                          void *quantizedActivation, int64_t M,
                                          int64_t K, int64_t batchCount,
                                          float inputScale, int inputActivation,
                                          const float *gate,
                                          int gateActivation) {
  if (!activation || !quantizedActivation) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_quantize_q8_1_prologue: null tensor\n");
    return -1;
  }
  int64_t totalRows = 0;
  if (!validRowCount(M, batchCount, totalRows) || K <= 0 ||
      K % kQ8BlockElements != 0 ||
      inputActivation < HIP_KQUANT_QUANTIZE_INPUT_NONE ||
      inputActivation > HIP_KQUANT_QUANTIZE_INPUT_RELU_SQR ||
      gateActivation < HIP_KQUANT_QUANTIZE_GATE_NONE ||
      gateActivation > HIP_KQUANT_QUANTIZE_GATE_SIGMOID ||
      !std::isfinite(inputScale)) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_quantize_q8_1_prologue: dimensions "
                 "must be positive, K divisible by 32, and the activations "
                 "known\n");
    return -1;
  }
  if (reinterpret_cast<uintptr_t>(quantizedActivation) % alignof(Q8_1Block) !=
      0) {
    std::fprintf(stderr, "[custom_kernels] hip_quantize_q8_1_prologue: "
                         "output is not Q8_1-aligned\n");
    return -1;
  }
  size_t ignoredBytes = 0;
  if (!q8ScratchSize(M, K, batchCount, ignoredBytes)) {
    std::fprintf(stderr, "[custom_kernels] hip_quantize_q8_1_prologue: Q8_1 "
                         "byte size overflow\n");
    return -1;
  }
  const int waveSize = deviceWaveSize();
  if ((waveSize != 32 && waveSize != 64) || kThreads % waveSize != 0) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_quantize_q8_1_prologue: unsupported "
                 "wave size %d\n",
                 waveSize);
    return -1;
  }
  const int wavesPerBlock = kThreads / waveSize;
  const int64_t blockCount = totalRows * (K / kQ8BlockElements);
  const int64_t grid =
      blockCount / wavesPerBlock + (blockCount % wavesPerBlock != 0);
  if (grid > static_cast<int64_t>(std::numeric_limits<unsigned>::max())) {
    std::fprintf(
        stderr, "[custom_kernels] hip_quantize_q8_1_prologue: grid overflow\n");
    return -1;
  }
  (void)hipGetLastError();
  hipLaunchKernelGGL(quantizeQ8_1PrologueKernel,
                     dim3(static_cast<unsigned>(grid)), dim3(kThreads), 0,
                     static_cast<hipStream_t>(stream), activation, gate,
                     static_cast<Q8_1Block *>(quantizedActivation), blockCount,
                     resolveQ8SumMode(kSumIntegerForOneRow, totalRows),
                     inputScale, inputActivation, gateActivation);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hip_skip_rms_norm_q8_1(
    void *stream, const float *lhs, const float *rhs, const float *scale,
    float *residual, void *quantizedActivation, int64_t rowCount, int64_t K,
    float epsilon, float *normalized, const float *rhsScale, float rhsEpsilon) {
  if (!lhs || !rhs || !scale || !residual || !quantizedActivation) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_skip_rms_norm_q8_1: null tensor\n");
    return -1;
  }
  if (rowCount <= 0 || K <= 0 || K % kQ8BlockElements != 0 ||
      !std::isfinite(epsilon) || epsilon < 0.0f) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_skip_rms_norm_q8_1: dimensions "
                 "must be positive, K must be divisible by 32, and epsilon "
                 "must be finite and non-negative\n");
    return -1;
  }
  if (reinterpret_cast<uintptr_t>(quantizedActivation) % alignof(Q8_1Block) !=
      0) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_skip_rms_norm_q8_1: output is not "
                 "Q8_1-aligned\n");
    return -1;
  }
  size_t ignoredBytes = 0;
  if (!q8ScratchSize(rowCount, K, /*batchCount=*/1, ignoredBytes) ||
      rowCount > static_cast<int64_t>(std::numeric_limits<unsigned>::max())) {
    std::fprintf(stderr, "[custom_kernels] hip_skip_rms_norm_q8_1: tensor size "
                         "or launch grid overflow\n");
    return -1;
  }
  const int waveSize = deviceWaveSize();
  if ((waveSize != 32 && waveSize != 64) || kThreads % waveSize != 0) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_skip_rms_norm_q8_1: unsupported "
                 "wave size %d\n",
                 waveSize);
    return -1;
  }

  const int effectiveSumMode = resolveQ8SumMode(kSumIntegerForOneRow, rowCount);
  // Few rows (a decode step's one) leave the device idle but for their
  // workgroups: four (or two) times the waves quantize a row's blocks in a
  // quarter (a half) of the turns.
  constexpr int kFewRows = 64;
  // Few rows of a K no power-of-two block divides (2688, 2880): the most
  // waves, up to four blocks' worth, whose turns cover K exactly, so each
  // thread keeps its values for the quantization instead of reading them
  // back.
  int exactThreads = 0;
  if (rowCount <= kFewRows && K % (2 * kThreads) != 0)
    for (int64_t turns = 2; turns <= 32 && exactThreads == 0; ++turns)
      if (K % turns == 0 && (K / turns) % kQ8BlockElements == 0 &&
          K / turns <= 4 * kThreads && K / turns > kThreads)
        exactThreads = static_cast<int>(K / turns);
  // Many rows of up to 8K values: the row kernel, where its float4 reads are
  // aligned.
  constexpr int kRowsKernelChunks = 8;
  const auto aligned16 = [](const void *p) {
    return reinterpret_cast<uintptr_t>(p) % 16 == 0;
  };
  const bool rowsKernel =
      rowCount > kFewRows && K <= 4 * kThreads * kRowsKernelChunks &&
      aligned16(lhs) && aligned16(rhs) && aligned16(scale) &&
      aligned16(residual) && (!normalized || aligned16(normalized)) &&
      (!rhsScale || aligned16(rhsScale));
  if (rowsKernel)
    hipLaunchKernelGGL(
        (addRmsNormQuantizeRowsKernel<kThreads, kRowsKernelChunks>),
        dim3(static_cast<unsigned>(rowCount)), dim3(kThreads), 0,
        static_cast<hipStream_t>(stream), lhs, rhs, scale, residual,
        static_cast<Q8_1Block *>(quantizedActivation), K, epsilon,
        effectiveSumMode, normalized, rhsScale, rhsEpsilon);
  else if (exactThreads != 0)
    hipLaunchKernelGGL(
        addRmsNormQuantizeQ8_1Kernel<4 * kThreads>,
        dim3(static_cast<unsigned>(rowCount)), dim3(exactThreads), 0,
        static_cast<hipStream_t>(stream), lhs, rhs, scale, residual,
        static_cast<Q8_1Block *>(quantizedActivation), K, epsilon,
        effectiveSumMode, normalized, rhsScale, rhsEpsilon);
  else if (rowCount <= kFewRows && K % (4 * kThreads) == 0)
    hipLaunchKernelGGL(
        addRmsNormQuantizeQ8_1Kernel<4 * kThreads>,
        dim3(static_cast<unsigned>(rowCount)), dim3(4 * kThreads), 0,
        static_cast<hipStream_t>(stream), lhs, rhs, scale, residual,
        static_cast<Q8_1Block *>(quantizedActivation), K, epsilon,
        effectiveSumMode, normalized, rhsScale, rhsEpsilon);
  else if (rowCount <= kFewRows && K % (2 * kThreads) == 0)
    hipLaunchKernelGGL(
        addRmsNormQuantizeQ8_1Kernel<2 * kThreads>,
        dim3(static_cast<unsigned>(rowCount)), dim3(2 * kThreads), 0,
        static_cast<hipStream_t>(stream), lhs, rhs, scale, residual,
        static_cast<Q8_1Block *>(quantizedActivation), K, epsilon,
        effectiveSumMode, normalized, rhsScale, rhsEpsilon);
  else
    hipLaunchKernelGGL(addRmsNormQuantizeQ8_1Kernel<kThreads>,
                       dim3(static_cast<unsigned>(rowCount)), dim3(kThreads), 0,
                       static_cast<hipStream_t>(stream), lhs, rhs, scale,
                       residual, static_cast<Q8_1Block *>(quantizedActivation),
                       K, epsilon, effectiveSumMode, normalized, rhsScale,
                       rhsEpsilon);
  const hipError_t error = hipGetLastError();
  if (error != hipSuccess) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_skip_rms_norm_q8_1 launch failed: "
                 "%s\n",
                 hipGetErrorString(error));
  }
  return static_cast<int>(error);
}

extern "C" int hip_kquant_matmul_q8_1_parts(void *stream,
                                            const void *quantizedActivation,
                                            const void *const *packedWeights,
                                            float *const *outputs,
                                            const int64_t *Ns, int parts,
                                            int64_t K, int formatId) {
  const int64_t blockElements = formatBlockElements(formatId);
  if (!quantizedActivation || !packedWeights || !outputs || !Ns || parts < 1 ||
      parts > kMaxMmvqParts || K <= 0 || blockElements <= 0 ||
      K % blockElements != 0 ||
      reinterpret_cast<uintptr_t>(quantizedActivation) % alignof(Q8_1Block) !=
          0) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul_q8_1_parts: "
                         "invalid arguments\n");
    return -1;
  }
  MmvqParts table{};
  table.count = parts;
  for (int p = 0; p < parts; ++p) {
    if (!packedWeights[p] || !outputs[p] || Ns[p] <= 0)
      return -1;
    table.weights[p] = packedWeights[p];
    table.outputs[p] = outputs[p];
    table.first[p + 1] = table.first[p] + Ns[p];
  }
  DeviceLaunchInfo deviceInfo{};
  if (!getDeviceLaunchInfo(deviceInfo))
    return -1;
  // The parts as one product of all their rows.
  const KquantMmvqConfig config =
      mmvqLaunch(hipdnn_ep::kKquantMmvqDense, formatId, table.first[parts], K,
                 1, deviceInfo);
  if (validatedMmvqThreads(deviceInfo.waveSize, config.threads) <= 0)
    return -1;
  const int64_t grid = laneGroupGrid(table.first[parts], config.threads,
                                     config.lanes, deviceInfo.waveSize);
  if (grid == 0)
    return -1;
  // One row: its Q8_1 sums are integers (hip/kquant_abi.h).
  const int status = visitWeightFormat(formatId, true, [&](auto format) {
    using Format = decltype(format);
    using Block = typename Format::Block;
    for (int p = 0; p < parts; ++p)
      if (reinterpret_cast<uintptr_t>(packedWeights[p]) % alignof(Block) != 0)
        return -1;
    return withMulMatIdLanes(config.lanes, [&](auto lanesConstant) {
      (void)hipGetLastError();
      hipLaunchKernelGGL(
          (kquantMmvqPartsKernel<Block, Format::Dot,
                                 decltype(lanesConstant)::value>),
          dim3(static_cast<unsigned>(grid)), dim3(config.threads), 0,
          static_cast<hipStream_t>(stream),
          static_cast<const Q8_1Block *>(quantizedActivation), table, K);
      return static_cast<int>(hipGetLastError());
    });
  });
  if (status == kUnsupportedFormat) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_kquant_matmul_q8_1_parts: "
                 "unsupported format_id=%d\n",
                 formatId);
    return -1;
  }
  return status;
}

extern "C" int hip_rms_norm_q8_1(void *stream, const float *input,
                                 const float *gate, const float *gamma,
                                 int64_t gamma_period,
                                 void *quantized_activation, int64_t rows,
                                 int64_t K, int64_t group_width,
                                 float epsilon) {
  int64_t groups = 0;
  if (!input || !gamma || !quantized_activation || rows <= 0 ||
      group_width <= 0 || group_width % kQ8BlockElements != 0 || K <= 0 ||
      K % group_width != 0 ||
      (gamma_period != group_width && gamma_period != K) ||
      !std::isfinite(epsilon) || epsilon < 0.0f ||
      __builtin_mul_overflow(rows, K / group_width, &groups) ||
      groups > static_cast<int64_t>(std::numeric_limits<unsigned>::max()) ||
      reinterpret_cast<uintptr_t>(quantized_activation) % alignof(Q8_1Block) !=
          0) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_rms_norm_q8_1: invalid arguments\n");
    return -1;
  }
  // The most threads, whole Q8 blocks of them, that divide a group: each
  // step of the workgroup covers it exactly.
  int threads = kQ8BlockElements;
  for (int64_t candidate = kMaxNormThreads; candidate > kQ8BlockElements;
       candidate -= kQ8BlockElements)
    if (group_width % candidate == 0) {
      threads = static_cast<int>(candidate);
      break;
    }
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      rmsNormQuantizeQ8_1Kernel, dim3(static_cast<unsigned>(groups)),
      dim3(threads), 0, static_cast<hipStream_t>(stream), input, gate, gamma,
      gamma_period, static_cast<Q8_1Block *>(quantized_activation), group_width,
      epsilon, resolveQ8SumMode(kSumIntegerForOneRow, rows));
  return static_cast<int>(hipGetLastError());
}

namespace {

int kquantMatmulQ8_1(void *stream, const void *quantizedActivation,
                     const void *packedWeights, float *output, int64_t M,
                     int64_t N, int64_t K, int64_t batchCount, int formatId,
                     Q8Out q8) {
  if (!quantizedActivation || !packedWeights || !output) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_kquant_matmul_q8_1: null tensor\n");
    return -1;
  }
  const int64_t blockElements = formatBlockElements(formatId);
  int64_t totalRows = 0;
  if (!validRowCount(M, batchCount, totalRows) || N <= 0 || K <= 0 ||
      blockElements <= 0 || K % blockElements != 0) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_kquant_matmul_q8_1: dimensions "
                 "must be positive and K must be divisible by the selected "
                 "format's block size\n");
    return -1;
  }

  // A single row's sum field holds the integer sum (hip/kquant_abi.h).
  const int status =
      visitWeightFormat(formatId, totalRows == 1, [&](auto format) {
        using Format = decltype(format);
        return launchPrepared<typename Format::Block, Format::Dot>(
            stream, quantizedActivation, packedWeights, output, M, N, K,
            batchCount, q8, formatId);
      });
  if (status != kUnsupportedFormat)
    return status;
  std::fprintf(stderr,
               "[custom_kernels] hip_kquant_matmul_q8_1: unsupported "
               "format_id=%d\n",
               formatId);
  return -1;
}

} // namespace

extern "C" int hip_kquant_matmul_q8_1(void *stream,
                                      const void *quantizedActivation,
                                      const void *packedWeights, float *output,
                                      int64_t M, int64_t N, int64_t K,
                                      int64_t batchCount, int formatId) {
  return kquantMatmulQ8_1(stream, quantizedActivation, packedWeights, output, M,
                          N, K, batchCount, formatId, Q8Out{});
}

namespace {

int kquantSwigluQ8_1(void *stream, const void *quantizedActivation,
                     const void *gateWeights, const void *upWeights,
                     float *output, int64_t M, int64_t N, int64_t K,
                     int64_t batchCount, int gateFormatId, int upFormatId,
                     int activation, void *outputScratch,
                     size_t outputScratchSize, Q8Out q8) {
  if (!quantizedActivation || !gateWeights || !upWeights || !output) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_swiglu_q8_1: null "
                         "required tensor\n");
    return -1;
  }
  int64_t totalRows = 0;
  if (!validRowCount(M, batchCount, totalRows) || N <= 0 || K <= 0) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_swiglu_q8_1: dimensions "
                         "must be positive\n");
    return -1;
  }
  if (activation != HIP_KQUANT_GLU_SILU &&
      activation != HIP_KQUANT_GLU_GELU_TANH) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_kquant_swiglu_q8_1: unknown "
                 "activation %d\n",
                 activation);
    return -1;
  }
  if (reinterpret_cast<uintptr_t>(output) % alignof(float) != 0) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_swiglu_q8_1: output is "
                         "not float-aligned\n");
    return -1;
  }
  if (reinterpret_cast<uintptr_t>(quantizedActivation) % alignof(Q8_1Block) !=
      0) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_swiglu_q8_1: prepared "
                         "activation is not Q8_1-aligned\n");
    return -1;
  }

  if (!alignedForFormat(gateWeights, gateFormatId) ||
      !alignedForFormat(upWeights, upFormatId)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_swiglu_q8_1: unsupported "
                         "format or misaligned packed weights\n");
    return -1;
  }
  size_t ignoredQ8Bytes = 0;
  if (!packedWeightSizeFits(gateFormatId, N, K) ||
      !packedWeightSizeFits(upFormatId, N, K) ||
      !f32TensorSizesFit(M, N, K, batchCount) ||
      !q8ScratchSize(M, K, batchCount, ignoredQ8Bytes)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_swiglu_q8_1: tensor "
                         "byte size overflow\n");
    return -1;
  }

  if (M == 1) {
    DeviceLaunchInfo deviceInfo{};
    if (!getDeviceLaunchInfo(deviceInfo) ||
        (deviceInfo.waveSize != 32 && deviceInfo.waveSize != 64) ||
        kThreads % deviceInfo.waveSize != 0) {
      std::fprintf(stderr, "[custom_kernels] hip_kquant_swiglu_q8_1: "
                           "unsupported device wave size\n");
      return -1;
    }
    // A single row's sum field holds the integer sum (hip/kquant_abi.h).
    const int status = visitSwiGluFormats(
        gateFormatId, upFormatId, totalRows == 1, [&](auto gate, auto up) {
          using Gate = decltype(gate);
          using Up = decltype(up);
          return launchMmvqSwiGlu<typename Gate::Block, typename Up::Block,
                                  Gate::Dot, Up::Dot>(
              stream, quantizedActivation, gateWeights, upWeights, output, N, K,
              batchCount, activation, deviceInfo, gateFormatId, q8);
        });
    if (status != kUnsupportedFormat)
      return status;
    std::fprintf(stderr,
                 "[custom_kernels] hip_kquant_swiglu_q8_1: no fused kernel "
                 "for formats %d and %d\n",
                 gateFormatId, upFormatId);
    return -1;
  }

  if (!positiveProductFits(M, N) || !positiveProductFits(M * N, batchCount)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_swiglu_q8_1: output "
                         "element count overflow\n");
    return -1;
  }
  const uint64_t outputElements = static_cast<uint64_t>(M * N * batchCount);
  if (outputElements > std::numeric_limits<size_t>::max() / sizeof(float) ||
      !outputScratch ||
      reinterpret_cast<uintptr_t>(outputScratch) % alignof(float) != 0 ||
      outputScratchSize < static_cast<size_t>(outputElements) * sizeof(float)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_swiglu_q8_1: M>1 "
                         "requires sufficient output scratch\n");
    return -1;
  }

  auto *gateOutput = static_cast<float *>(outputScratch);
  int status =
      hip_kquant_matmul_q8_1(stream, quantizedActivation, gateWeights,
                             gateOutput, M, N, K, batchCount, gateFormatId);
  if (status != 0)
    return status;
  status = hip_kquant_matmul_q8_1(stream, quantizedActivation, upWeights,
                                  output, M, N, K, batchCount, upFormatId);
  if (status != 0)
    return status;
  return hip_kquant_glu_f32(stream, gateOutput, output, output,
                            static_cast<int64_t>(outputElements), activation);
}

} // namespace

extern "C" int hip_kquant_swiglu_q8_1(
    void *stream, const void *quantizedActivation, const void *gateWeights,
    const void *upWeights, float *output, int64_t M, int64_t N, int64_t K,
    int64_t batchCount, int gateFormatId, int upFormatId, int activation,
    void *outputScratch, size_t outputScratchSize) {
  return kquantSwigluQ8_1(stream, quantizedActivation, gateWeights, upWeights,
                          output, M, N, K, batchCount, gateFormatId, upFormatId,
                          activation, outputScratch, outputScratchSize,
                          Q8Out{});
}

extern "C" int hip_kquant_matmul(void *stream, const float *activation,
                                 const void *packedWeights, float *output,
                                 int64_t M, int64_t N, int64_t K,
                                 int64_t batchCount, int formatId,
                                 void *q8Scratch, size_t q8ScratchBytes) {
  if (!activation || !packedWeights || !output) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul: null tensor\n");
    return -1;
  }
  const int64_t blockElements = formatBlockElements(formatId);
  if (M <= 0 || N <= 0 || K <= 0 || batchCount <= 0 || blockElements <= 0 ||
      K % blockElements != 0) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul: dimensions must "
                         "be positive and K must be divisible by the selected "
                         "format's block size\n");
    return -1;
  }

  // The activation is quantized here: one row holds its integer sums, but
  // Q5_K's product reads d * sum(q) even then.
  const bool q5k = formatId == HIP_KQUANT_FORMAT_Q5_K;
  const int sumMode = q5k ? kSumScaleTimesQuantized : kSumIntegerForOneRow;
  const bool integerSum = !q5k && M == 1 && batchCount == 1;
  const int status = visitWeightFormat(formatId, integerSum, [&](auto format) {
    using Format = decltype(format);
    return launch<typename Format::Block, Format::Dot>(
        stream, activation, packedWeights, output, M, N, K, batchCount, sumMode,
        q8Scratch, q8ScratchBytes, formatId);
  });
  if (status != kUnsupportedFormat)
    return status;
  std::fprintf(stderr,
               "[custom_kernels] hip_kquant_matmul: unsupported "
               "format_id=%d\n",
               formatId);
  return -1;
}

// The routed products' Q8_1 activations follow the dense ones': a single row
// of them all holds its integer sums (hip/kquant_abi.h).

namespace {

int kquantMulMatIdQ8_1(void *stream, const void *quantized_activations,
                       const void *packed_weights, const int32_t *expert_ids,
                       const float *bias, float *output, int64_t token_count,
                       int64_t activation_routes, int64_t selected_experts,
                       int64_t expert_count, int64_t N, int64_t K, int formatId,
                       void *device_error_flag, Q8Out q8) {
  if (!quantized_activations || !packed_weights || !expert_ids || !output ||
      !device_error_flag ||
      !validRoutedShape(token_count, activation_routes, selected_experts,
                        expert_count, N, K, formatBlockElements(formatId)) ||
      !alignedRoutedTensors(quantized_activations, expert_ids, output,
                            device_error_flag) ||
      !alignedForFormat(packed_weights, formatId)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_mul_mat_id_q8_1: "
                         "invalid arguments\n");
    return -1;
  }
  DeviceLaunchInfo device{};
  if (!getDeviceLaunchInfo(device)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_mul_mat_id_q8_1: cannot "
                         "determine device properties\n");
    return -1;
  }
  const bool integerSum = token_count * activation_routes == 1;
  int *flag = static_cast<int *>(device_error_flag);
  const int status = visitWeightFormat(formatId, integerSum, [&](auto format) {
    using Format = decltype(format);
    return launchMulMatIdQ8<typename Format::Block, Format::Dot>(
        stream, quantized_activations, packed_weights, expert_ids, bias, output,
        token_count, activation_routes, selected_experts, expert_count, N, K,
        flag, device, formatId, q8);
  });
  if (status != kUnsupportedFormat)
    return status;
  std::fprintf(stderr,
               "[custom_kernels] hip_kquant_mul_mat_id_q8_1: unsupported "
               "format_id=%d\n",
               formatId);
  return -1;
}

} // namespace

extern "C" int hip_kquant_mul_mat_id_q8_1(
    void *stream, const void *quantized_activations, const void *packed_weights,
    const int32_t *expert_ids, const float *bias, float *output,
    int64_t token_count, int64_t activation_routes, int64_t selected_experts,
    int64_t expert_count, int64_t N, int64_t K, int formatId,
    void *device_error_flag) {
  return kquantMulMatIdQ8_1(stream, quantized_activations, packed_weights,
                            expert_ids, bias, output, token_count,
                            activation_routes, selected_experts, expert_count,
                            N, K, formatId, device_error_flag, Q8Out{});
}

namespace {

int kquantMulMatIdSwigluQ8_1(
    void *stream, const void *quantized_activations, const void *gate_weights,
    const void *up_weights, const int32_t *expert_ids, float *output,
    int64_t token_count, int64_t activation_routes, int64_t selected_experts,
    int64_t expert_count, int64_t N, int64_t K, int gate_format_id,
    int up_format_id, const float *gate_bias, const float *up_bias, float alpha,
    float beta, float limit, void *device_error_flag, Q8Out q8, int gelu = 0,
    int64_t expert_rows = 0, int64_t gate_row_offset = 0,
    int64_t up_row_offset = 0) {
  const int64_t upBlockElements = formatBlockElements(up_format_id);
  if (!quantized_activations || !gate_weights || !up_weights || !expert_ids ||
      !output || !device_error_flag ||
      !validRoutedShape(token_count, activation_routes, selected_experts,
                        expert_count, N, K,
                        formatBlockElements(gate_format_id)) ||
      upBlockElements <= 0 || K % upBlockElements != 0 ||
      !alignedRoutedTensors(quantized_activations, expert_ids, output,
                            device_error_flag) ||
      !alignedForFormat(gate_weights, gate_format_id) ||
      !alignedForFormat(up_weights, up_format_id) || !std::isfinite(alpha) ||
      !std::isfinite(beta) || !std::isfinite(limit)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_mul_mat_id_glu_q8_1: "
                         "invalid arguments\n");
    return -1;
  }
  DeviceLaunchInfo device{};
  if (!getDeviceLaunchInfo(device)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_mul_mat_id_swiglu_q8_1: "
                         "cannot determine device properties\n");
    return -1;
  }
  // A tile of two columns writes them within one Q8_1 block.
  const bool wide = useWideExpertOutputTile(token_count, N, device) &&
                    (!q8.blocks || N % 2 == 0);
  const bool integerSum = token_count * activation_routes == 1;
  int *flag = static_cast<int *>(device_error_flag);
  RoutedGlu glu{gate_bias, up_bias, alpha, beta, limit};
  glu.gelu = gelu;
  glu.expertRows = expert_rows;
  glu.gateOffset = gate_row_offset;
  glu.upOffset = up_row_offset;
  if (expert_rows != 0 &&
      (gate_bias || up_bias || gate_row_offset < 0 || up_row_offset < 0 ||
       gate_row_offset + N > expert_rows || up_row_offset + N > expert_rows)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_mul_mat_id_glu_q8_1: "
                         "invalid fused gate-up rows\n");
    return -1;
  }
  const int status = visitSwiGluFormats(
      gate_format_id, up_format_id, integerSum, [&](auto gate, auto up) {
        using Gate = decltype(gate);
        using Up = decltype(up);
        if (wide)
          return launchMulMatIdSwiGluQ8<
              typename Gate::Block, typename Up::Block, Gate::Dot, Up::Dot, 2>(
              stream, quantized_activations, gate_weights, up_weights,
              expert_ids, output, glu, token_count, activation_routes,
              selected_experts, expert_count, N, K, flag, device,
              gate_format_id, q8);
        return launchMulMatIdSwiGluQ8<typename Gate::Block, typename Up::Block,
                                      Gate::Dot, Up::Dot, 1>(
            stream, quantized_activations, gate_weights, up_weights, expert_ids,
            output, glu, token_count, activation_routes, selected_experts,
            expert_count, N, K, flag, device, gate_format_id, q8);
      });
  if (status != kUnsupportedFormat)
    return status;
  std::fprintf(stderr,
               "[custom_kernels] hip_kquant_mul_mat_id_glu_q8_1: "
               "unsupported format pair %d/%d\n",
               gate_format_id, up_format_id);
  return -1;
}

/// The Q8_1 output of a `_q8out` entry point: `rows` rows of N values (N a
/// multiple of 32), or false.
bool q8OutOf(void *q8Output, int activation, unsigned *counters, int64_t rows,
             int64_t N, Q8Out &q8) {
  if (!q8Output || !counters || N % kQ8BlockElements != 0 ||
      (activation != 0 && activation != 2) ||
      reinterpret_cast<uintptr_t>(q8Output) % alignof(Q8_1Block) != 0)
    return false;
  q8.blocks = static_cast<Q8_1Block *>(q8Output);
  q8.counters = counters;
  q8.activation = activation;
  q8.sumMode = resolveQ8SumMode(kSumIntegerForOneRow, rows);
  return true;
}

} // namespace

extern "C" int hip_kquant_matmul_q8_1_q8out(
    void *stream, const void *quantized_activation, const void *packed_weights,
    float *output, int64_t M, int64_t N, int64_t K, int64_t batch_count,
    int format_id, void *q8_output, int output_activation,
    unsigned *block_counters) {
  Q8Out q8;
  if (!q8OutOf(q8_output, output_activation, block_counters, M * batch_count, N,
               q8)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_matmul_q8_1_q8out: "
                         "invalid Q8_1 output\n");
    return -1;
  }
  // One row a batch runs MMVQ, which quantizes as it writes; more rows are
  // quantized after.
  if (M == 1)
    return kquantMatmulQ8_1(stream, quantized_activation, packed_weights,
                            output, M, N, K, batch_count, format_id, q8);
  const int status =
      kquantMatmulQ8_1(stream, quantized_activation, packed_weights, output, M,
                       N, K, batch_count, format_id, Q8Out{});
  return status != 0
             ? status
             : hip_quantize_q8_1_prologue(stream, output, q8_output, M, N,
                                          batch_count, 1.0f, output_activation,
                                          nullptr, 0);
}

extern "C" int hip_kquant_swiglu_q8_1_q8out(
    void *stream, const void *quantized_activation, const void *gate_weights,
    const void *up_weights, float *output, int64_t M, int64_t N, int64_t K,
    int64_t batch_count, int gate_format_id, int up_format_id, int activation,
    void *output_scratch, size_t output_scratch_size, void *q8_output,
    unsigned *block_counters) {
  Q8Out q8;
  if (!q8OutOf(q8_output, 0, block_counters, M * batch_count, N, q8)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_swiglu_q8_1_q8out: "
                         "invalid Q8_1 output\n");
    return -1;
  }
  if (M == 1)
    return kquantSwigluQ8_1(stream, quantized_activation, gate_weights,
                            up_weights, output, M, N, K, batch_count,
                            gate_format_id, up_format_id, activation,
                            output_scratch, output_scratch_size, q8);
  const int status = kquantSwigluQ8_1(
      stream, quantized_activation, gate_weights, up_weights, output, M, N, K,
      batch_count, gate_format_id, up_format_id, activation, output_scratch,
      output_scratch_size, Q8Out{});
  return status != 0
             ? status
             : hip_quantize_q8_1(stream, output, q8_output, M, N, batch_count);
}

extern "C" int hip_kquant_mul_mat_id_q8_1_q8out(
    void *stream, const void *quantized_activations, const void *packed_weights,
    const int32_t *expert_ids, const float *bias, float *output,
    int64_t token_count, int64_t activation_routes, int64_t selected_experts,
    int64_t expert_count, int64_t N, int64_t K, int format_id,
    void *device_error_flag, void *q8_output, int output_activation,
    unsigned *block_counters) {
  Q8Out q8;
  if (!q8OutOf(q8_output, output_activation, block_counters,
               token_count * selected_experts, N, q8)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_mul_mat_id_q8_1_q8out: "
                         "invalid Q8_1 output\n");
    return -1;
  }
  return kquantMulMatIdQ8_1(stream, quantized_activations, packed_weights,
                            expert_ids, bias, output, token_count,
                            activation_routes, selected_experts, expert_count,
                            N, K, format_id, device_error_flag, q8);
}

extern "C" int hip_kquant_mul_mat_id_glu_q8_1(
    void *stream, const void *quantized_activations, const void *gate_weights,
    const void *up_weights, const int32_t *expert_ids, float *output,
    int64_t token_count, int64_t activation_routes, int64_t selected_experts,
    int64_t expert_count, int64_t N, int64_t K, int gate_format_id,
    int up_format_id, const float *gate_bias, const float *up_bias, float alpha,
    float beta, float limit, int gelu, int64_t expert_rows,
    int64_t gate_row_offset, int64_t up_row_offset, void *device_error_flag,
    void *q8_output, unsigned *block_counters) {
  Q8Out q8;
  if (q8_output && !q8OutOf(q8_output, 0, block_counters,
                            token_count * selected_experts, N, q8)) {
    std::fprintf(stderr, "[custom_kernels] hip_kquant_mul_mat_id_glu_q8_1: "
                         "invalid Q8_1 output\n");
    return -1;
  }
  return kquantMulMatIdSwigluQ8_1(
      stream, quantized_activations, gate_weights, up_weights, expert_ids,
      output, token_count, activation_routes, selected_experts, expert_count, N,
      K, gate_format_id, up_format_id, gate_bias, up_bias, alpha, beta, limit,
      device_error_flag, q8, gelu, expert_rows, gate_row_offset, up_row_offset);
}

namespace {

int kquantMulMatIdWeightedSumQ8_1(
    void *stream, const void *quantized_activations, const void *packed_weights,
    const int32_t *expert_ids, const float *route_weights, const float *bias,
    float *output, int64_t token_count, int64_t selected_experts,
    int64_t expert_count, int64_t N, int64_t K, int formatId,
    void *device_error_flag, const RoutedAddend &addend) {
  if (!quantized_activations || !packed_weights || !expert_ids ||
      !route_weights || !output || !device_error_flag ||
      (addend.gate && !addend.values && !addend.sharedWeights) ||
      !validRoutedShape(token_count, selected_experts, selected_experts,
                        expert_count, N, K, formatBlockElements(formatId)) ||
      !alignedRoutedTensors(quantized_activations, expert_ids, output,
                            device_error_flag) ||
      reinterpret_cast<uintptr_t>(route_weights) % alignof(float) != 0 ||
      !alignedForFormat(packed_weights, formatId)) {
    std::fprintf(stderr, "[custom_kernels] "
                         "hip_kquant_mul_mat_id_weighted_sum_q8_1: invalid "
                         "arguments\n");
    return -1;
  }
  DeviceLaunchInfo device{};
  if (!getDeviceLaunchInfo(device)) {
    std::fprintf(stderr,
                 "[custom_kernels] hip_kquant_mul_mat_id_weighted_sum_q8_1: "
                 "cannot determine device properties\n");
    return -1;
  }
  const bool integerSum = token_count * selected_experts == 1;
  int *flag = static_cast<int *>(device_error_flag);
  const auto launch = [&](auto tileN) {
    constexpr int TileN = decltype(tileN)::value;
    return visitWeightFormat(formatId, integerSum, [&](auto format) {
      using Format = decltype(format);
      return launchMulMatIdWeightedSumQ8<typename Format::Block, Format::Dot,
                                         TileN>(
          stream, quantized_activations, packed_weights, expert_ids,
          route_weights, bias, addend, output, token_count, selected_experts,
          expert_count, N, K, flag, device, formatId);
    });
  };
  const int status = useWideExpertOutputTile(token_count, N, device)
                         ? launch(std::integral_constant<int, 2>{})
                         : launch(std::integral_constant<int, 1>{});
  if (status != kUnsupportedFormat)
    return status;
  std::fprintf(stderr,
               "[custom_kernels] hip_kquant_mul_mat_id_weighted_sum_q8_1: "
               "unsupported format_id=%d\n",
               formatId);
  return -1;
}

} // namespace

extern "C" int hip_kquant_mul_mat_id_weighted_sum_q8_1(
    void *stream, const void *quantized_activations, const void *packed_weights,
    const int32_t *expert_ids, const float *route_weights, const float *bias,
    float *output, int64_t token_count, int64_t selected_experts,
    int64_t expert_count, int64_t N, int64_t K, int formatId,
    void *device_error_flag, const float *addend, const float *addend_gate,
    const void *shared_activation, const void *shared_weights, int64_t shared_K,
    int shared_format_id, const float *expert_scale) {
  if (shared_activation &&
      (addend || !shared_weights || shared_K <= 0 ||
       shared_K % kQ8BlockElements != 0 ||
       shared_format_id != HIP_KQUANT_FORMAT_Q8_0 ||
       !alignedForFormat(shared_weights, shared_format_id) ||
       reinterpret_cast<uintptr_t>(shared_activation) % alignof(Q8_1Block) !=
           0)) {
    std::fprintf(stderr, "[custom_kernels] "
                         "hip_kquant_mul_mat_id_weighted_sum_q8_1: "
                         "invalid shared expert\n");
    return -1;
  }
  RoutedAddend routed{addend, addend_gate};
  if (shared_activation) {
    routed.sharedActivation = static_cast<const Q8_1Block *>(shared_activation);
    routed.sharedWeights =
        static_cast<const kquant_view::Q8ZeroBlock *>(shared_weights);
    routed.sharedK = shared_K;
  }
  routed.expertScale = expert_scale;
  return kquantMulMatIdWeightedSumQ8_1(
      stream, quantized_activations, packed_weights, expert_ids, route_weights,
      bias, output, token_count, selected_experts, expert_count, N, K, formatId,
      device_error_flag, routed);
}

extern "C" int hip_kquant_moe_weighted_sum_f32(
    void *stream, const float *projected, const int32_t *expert_ids,
    const float *route_weights, const float *bias, float *output,
    int64_t tokens, int64_t selected_experts, int64_t N, int64_t expert_count,
    void *device_error_flag, const float *addend, const float *addend_gate,
    const float *expert_scale) {
  if (!stream || !projected || !expert_ids || !route_weights || !output ||
      !device_error_flag || tokens <= 0 || selected_experts <= 0 || N <= 0 ||
      !positiveProductFits(tokens, N) || (addend_gate && !addend))
    return -1;
  constexpr int threads = 256;
  RoutedAddend routed{addend, addend_gate};
  routed.expertScale = expert_scale;
  const auto launch = [&](auto kernel, int64_t columnsPerThread) {
    const int64_t work = tokens * N / columnsPerThread;
    hipLaunchKernelGGL(
        kernel, dim3(static_cast<unsigned>((work + threads - 1) / threads)),
        dim3(threads), 0, static_cast<hipStream_t>(stream), projected,
        expert_ids, route_weights, bias, routed, output, tokens,
        selected_experts, N, expert_count,
        static_cast<int *>(device_error_flag));
  };
  const auto aligned = [](const float *p) {
    return reinterpret_cast<uintptr_t>(p) % (4 * sizeof(float)) == 0;
  };
  (void)hipGetLastError();
  if (N % 4 == 0 && aligned(projected) && aligned(output) &&
      (!bias || aligned(bias)))
    launch(moeWeightedSumKernel<4>, 4);
  else
    launch(moeWeightedSumKernel<1>, 1);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hip_kquant_moe_glu_f32(
    void *stream, const float *gate, const float *up, float *output,
    const int32_t *expert_ids, const float *gate_bias, const float *up_bias,
    int64_t rows, int64_t N, int64_t expert_count, float alpha, float beta,
    float limit, void *device_error_flag) {
  if (!stream || !gate || !up || !output || !expert_ids || !device_error_flag ||
      rows <= 0 || N <= 0 || expert_count <= 0 ||
      !positiveProductFits(rows, N) || !std::isfinite(alpha) ||
      !std::isfinite(beta) || !std::isfinite(limit))
    return -1;
  constexpr int threads = 256;
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      moeGluKernel,
      dim3(static_cast<unsigned>((rows * N + threads - 1) / threads)),
      dim3(threads), 0, static_cast<hipStream_t>(stream), gate, up, output,
      expert_ids, RoutedGlu{gate_bias, up_bias, alpha, beta, limit}, rows, N,
      expert_count, static_cast<int *>(device_error_flag));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hip_kquant_moe_glu_fused_f32(
    void *stream, const float *product, float *output,
    const int32_t *expert_ids, int64_t rows, int64_t N, int64_t expert_count,
    int64_t row_width, int64_t gate_offset, int64_t up_offset, int gelu,
    float alpha, float beta, float limit, void *device_error_flag) {
  if (!stream || !product || !output || !expert_ids || !device_error_flag ||
      rows <= 0 || N <= 0 || expert_count <= 0 || gate_offset < 0 ||
      up_offset < 0 || gate_offset + N > row_width ||
      up_offset + N > row_width || !positiveProductFits(rows, row_width))
    return -1;
  RoutedGlu glu{nullptr, nullptr, alpha, beta, limit};
  glu.gelu = gelu;
  glu.expertRows = row_width;
  glu.gateOffset = gate_offset;
  glu.upOffset = up_offset;
  constexpr int threads = 256;
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      moeGluKernel,
      dim3(static_cast<unsigned>((rows * N + threads - 1) / threads)),
      dim3(threads), 0, static_cast<hipStream_t>(stream), product, product,
      output, expert_ids, glu, rows, N, expert_count,
      static_cast<int *>(device_error_flag));
  return static_cast<int>(hipGetLastError());
}

extern "C" int hip_kquant_glu_f32(void *stream, const float *gate,
                                  const float *up, float *output, int64_t count,
                                  int activation) {
  if (!gate || !up || !output || count <= 0)
    return -1;
  if (activation == HIP_KQUANT_GLU_SILU)
    return hip_swiglu(stream, gate, up, output, count, HIP_DTYPE_FLOAT32);
  if (activation != HIP_KQUANT_GLU_GELU_TANH)
    return -1;
  constexpr int threads = 256;
  const int64_t blocks = (count + threads - 1) / threads;
  if (blocks > static_cast<int64_t>(std::numeric_limits<unsigned>::max()))
    return -1;
  (void)hipGetLastError();
  hipLaunchKernelGGL(gegluKernel, dim3(static_cast<unsigned>(blocks)),
                     dim3(threads), 0, static_cast<hipStream_t>(stream), gate,
                     up, output, count);
  return static_cast<int>(hipGetLastError());
}

extern "C" int hip_kquant_moe_bias_f32(void *stream, float *output,
                                       const int32_t *expert_ids,
                                       const float *bias, int64_t rows,
                                       int64_t N, int64_t expert_count,
                                       void *device_error_flag) {
  if (!stream || !output || !expert_ids || !bias || !device_error_flag ||
      rows <= 0 || N <= 0 || expert_count <= 0 || !positiveProductFits(rows, N))
    return -1;
  constexpr int threads = 256;
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      moeBiasKernel,
      dim3(static_cast<unsigned>((rows * N + threads - 1) / threads)),
      dim3(threads), 0, static_cast<hipStream_t>(stream), output, expert_ids,
      bias, rows, N, expert_count, static_cast<int *>(device_error_flag));
  return static_cast<int>(hipGetLastError());
}
#endif
