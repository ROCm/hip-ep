/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * com.microsoft GatedDeltaNet: packed QKV, qwen gate, sigmoid beta, L2-normed
 * q/k, gated_delta update rule, fp32 V-major state.
 */

#include "hip_arch_compat.h"
#include "hip_custom_kernels.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <type_traits>

namespace {

constexpr int kLanes = 32;
constexpr int kBlockSize = 256;

__global__ void validateCaptureLengths(const int32_t *cu, int tokens,
                                       int batch, int *error) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index < batch &&
      (cu[0] != 0 || cu[batch] != tokens || cu[index] < 0 ||
       cu[index + 1] < cu[index] || cu[index + 1] > tokens))
    atomicExch(error, -1);
}

__device__ int captureLimit(int count, int capacity, int length) {
  return max(0, min(count, min(capacity, length)));
}

__global__ void captureCausalConv(
    const __half *input, const __half *weight, const int32_t *cu,
    const __half *bias, const __half *past, const int32_t *counts,
    __half *output, __half *present, __half *updates, int channels,
    int capacity, const int *error) {
  const int channel = blockIdx.x * blockDim.x + threadIdx.x;
  if (*error || channel >= channels)
    return;
  const int batch = blockIdx.y;
  const int start = cu[batch], end = cu[batch + 1];
  const int captured = captureLimit(counts[batch], capacity, end - start);
  const int64_t updateBase = static_cast<int64_t>(batch) * capacity * channels;
  for (int step = 0; step < capacity; ++step)
    updates[updateBase + static_cast<int64_t>(step) * channels + channel] =
        step < captured ? input[static_cast<int64_t>(start + step) * channels + channel]
                        : __float2half(0.0f);
  const int64_t state = (static_cast<int64_t>(batch) * channels + channel) * 3;
  __half history[3] = {past[state], past[state + 1], past[state + 2]};
  for (int token = start; token < end; ++token) {
    const int64_t offset = static_cast<int64_t>(token) * channels + channel;
    const __half current = input[offset];
    float sum = __half2float(bias[channel]);
    for (int index = 0; index < 3; ++index)
      sum += __half2float(history[index]) * __half2float(weight[channel * 4 + index]);
    sum += __half2float(current) * __half2float(weight[channel * 4 + 3]);
    output[offset] = __float2half(sum / (1.0f + expf(-sum)));
    history[0] = history[1];
    history[1] = history[2];
    history[2] = current;
  }
  for (int index = 0; index < 3; ++index)
    present[state + index] = history[index];
}

__device__ float captureWaveSum(float value) {
  for (int offset = warpSize / 2; offset > 0; offset /= 2)
    value += __shfl_down(value, offset);
  return __shfl(value, 0);
}

__global__ void captureGatedDelta(
    const __half *qkv, const int32_t *cu, const float *decay, const float *beta,
    const float *past, const float *aLog, const float *dtBias,
    const int32_t *counts, const int32_t *activity, __half *output,
    float *present, float *updates, int keyHeads, int valueHeads, int capacity,
    float scale, const int *error) {
  if (*error)
    return;
  const int lane = threadIdx.x % warpSize;
  const int row = blockIdx.x * (kBlockSize / warpSize) + threadIdx.x / warpSize;
  const int head = blockIdx.y, batch = blockIdx.z;
  const int keyGroup = valueHeads / keyHeads, keyHead = head / keyGroup;
  const int captured = *activity ? captureLimit(counts[batch], capacity,
                                                  cu[batch + 1] - cu[batch]) : 0;
  const int64_t updateWidth = static_cast<int64_t>(capacity) *
      (valueHeads + keyHeads * 128 + valueHeads * 128);
  auto *factors = updates + batch * updateWidth;
  auto *keys = factors + capacity * valueHeads;
  auto *deltas = keys + capacity * keyHeads * 128;
  const bool saveKey = row == 0 && head % keyGroup == 0;
  for (int step = captured; step < capacity; ++step) {
    if (row == 0 && lane == 0)
      factors[step * valueHeads + head] = 0;
    if (saveKey)
      for (int col = lane; col < 128; col += warpSize)
        keys[(step * keyHeads + keyHead) * 128 + col] = 0;
    if (lane == 0)
      deltas[(step * valueHeads + head) * 128 + row] = 0;
  }
  const int64_t stateBase = ((static_cast<int64_t>(batch) * valueHeads + head)
                             * 128 + row) * 128;
  float state[4];
  for (int col = lane, part = 0; col < 128; col += warpSize, ++part)
    state[part] = past[stateBase + col];
  for (int token = cu[batch]; token < cu[batch + 1]; ++token) {
    const int64_t tokenBase = static_cast<int64_t>(token) * (2 * keyHeads + valueHeads);
    const int64_t queryBase = (tokenBase + keyHead) * 128;
    const int64_t keyBase = queryBase + keyHeads * 128;
    const int64_t valueBase = (tokenBase + 2 * keyHeads + head) * 128;
    float query[4], key[4], qnorm = 0, knorm = 0;
    for (int col = lane, part = 0; col < 128; col += warpSize, ++part) {
      query[part] = __half2float(qkv[queryBase + col]);
      key[part] = __half2float(qkv[keyBase + col]);
      qnorm += query[part] * query[part];
      knorm += key[part] * key[part];
    }
    qnorm = rsqrtf(captureWaveSum(qnorm) + 1e-12f);
    knorm = rsqrtf(captureWaveSum(knorm) + 1e-12f);
    const int64_t gate = static_cast<int64_t>(token) * valueHeads + head;
    const float z = decay[gate] + dtBias[head];
    const float factor = expf(-expf(aLog[head]) *
                              (fmaxf(z, 0.0f) + log1pf(expf(-fabsf(z)))));
    float retrieved = 0;
    for (int col = lane, part = 0; col < 128; col += warpSize, ++part) {
      query[part] *= qnorm;
      key[part] *= knorm;
      state[part] *= factor;
      retrieved += state[part] * key[part];
    }
    const float delta = (__half2float(qkv[valueBase + row]) -
                         captureWaveSum(retrieved)) / (1.0f + expf(-beta[gate]));
    const int step = token - cu[batch];
    if (step < captured) {
      if (row == 0 && lane == 0)
        factors[step * valueHeads + head] = factor;
      if (saveKey)
        for (int col = lane, part = 0; col < 128; col += warpSize, ++part)
          keys[(step * keyHeads + keyHead) * 128 + col] = key[part];
      if (lane == 0)
        deltas[(step * valueHeads + head) * 128 + row] = delta;
    }
    float result = 0;
    for (int col = lane, part = 0; col < 128; col += warpSize, ++part) {
      state[part] = fmaf(key[part], delta, state[part]);
      result += state[part] * query[part];
    }
    result = captureWaveSum(result);
    if (lane == 0)
      output[gate * 128 + row] = __float2half(result * scale);
  }
  for (int col = lane, part = 0; col < 128; col += warpSize, ++part)
    present[stateBase + col] = state[part];
}

__device__ bool replayOverlaps(const float *a, int64_t aCount, const float *b,
                               int64_t bCount) {
  auto aStart = reinterpret_cast<uintptr_t>(a);
  auto bStart = reinterpret_cast<uintptr_t>(b);
  return aStart < bStart + bCount * sizeof(float) &&
         bStart < aStart + aCount * sizeof(float);
}

__global__ void validateReplay(const int64_t *metadata, int64_t sourceCount,
                               int64_t capsuleCount, int64_t outputCount,
                               const float *source, const float *capsule,
                               const float *destination, const float *output,
                               int *error) {
  if (*error)
    return;
  const int64_t heads = metadata[5], width = metadata[6];
  const int64_t keyWidth = metadata[7], keyHeads = metadata[8];
  const int64_t capacity = metadata[9], kept = metadata[10];
  if (heads <= 0 || heads > 65535 || keyHeads <= 0 || keyHeads > heads ||
      heads % keyHeads != 0 || width != 128 || keyWidth != 128 ||
      capacity <= 0 || capacity > 7 || kept <= 0 || kept > capacity) {
    *error = -1;
    return;
  }
  const int64_t stateSize = heads * width * keyWidth;
  const int64_t extents[] = {stateSize, stateSize, capacity * heads,
                             capacity * keyHeads * keyWidth,
                             capacity * heads * width};
  const int64_t sizes[] = {sourceCount, outputCount, capsuleCount,
                           capsuleCount, capsuleCount};
  for (int index = 0; index < 5; ++index) {
    const int64_t offset = metadata[index];
    if (offset < 0 || offset > sizes[index] ||
        extents[index] > sizes[index] - offset) {
      *error = -1;
      return;
    }
  }
  if ((source + metadata[0] != output + metadata[1] &&
       replayOverlaps(source + metadata[0], stateSize, output, outputCount)) ||
      (destination != output &&
       replayOverlaps(destination, outputCount, output, outputCount)) ||
      replayOverlaps(capsule, capsuleCount, output, outputCount))
    *error = -1;
}

__global__ void replayGatedDelta(const float *source, const float *capsule,
                                 const float *destination, float *output,
                                 int64_t outputCount, const int64_t *metadata,
                                 const int *error) {
  const int64_t out = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (*error || out >= outputCount)
    return;
  const int64_t heads = metadata[5], width = metadata[6];
  const int64_t keyWidth = metadata[7], keyHeads = metadata[8];
  const int64_t index = out - metadata[1];
  if (index < 0 || index >= heads * width * keyWidth) {
    if (destination != output)
      output[out] = destination[out];
    return;
  }
  const int64_t head = index / (width * keyWidth);
  const int64_t row = index / keyWidth % width, column = index % keyWidth;
  const int64_t keyHead = head * keyHeads / heads;
  float state = source[metadata[0] + index];
  for (int64_t step = 0; step < metadata[10]; ++step) {
    state *= capsule[metadata[2] + step * heads + head];
    state = fmaf(capsule[metadata[3] + (step * keyHeads + keyHead) * keyWidth + column],
                 capsule[metadata[4] + (step * heads + head) * width + row], state);
  }
  output[out] = state;
}

template <typename T> __device__ __forceinline__ float toF32(T x);
template <> __device__ __forceinline__ float toF32(float x) { return x; }
template <> __device__ __forceinline__ float toF32(__half x) {
  return __half2float(x);
}

template <typename T> __device__ __forceinline__ T fromF32(float x);
template <> __device__ __forceinline__ float fromF32(float x) { return x; }
template <> __device__ __forceinline__ __half fromF32(float x) {
  return __float2half(x);
}

template <int WIDTH> __device__ __forceinline__ float groupSum(float x) {
  for (int off = WIDTH / 2; off > 0; off >>= 1) {
    x += __shfl_xor(x, off, WIDTH);
  }
  return x;
}

__device__ __forceinline__ float softplus(float x) {
  return x > 20.0f ? x : log1pf(expf(x));
}

/// What llama.cpp's form (GGML's GATED_DELTA_NET) reads and writes beyond
/// the packed form's arguments: q, k and v apart ([B, T, H, D] each, q and k
/// of their own heads, which value head h reads h mod), and the state after
/// each of the step's last `snapshots` tokens, the newest first, `stateStride`
/// floats apart from `states` on.
struct GgmlForm {
  const float *q = nullptr;
  const float *k = nullptr;
  const float *v = nullptr;
  float *states = nullptr;
  int64_t stateStride = 0;
  int snapshots = 0;
};

/// The packed form's: nothing.
struct PackedForm {};
template <bool kGgml>
using FormOf = std::conditional_t<kGgml, GgmlForm, PackedForm>;

// TPR consecutive threads own one state row S[v, :] of one (batch, value
// head), E = DK / TPR contiguous floats each, held in registers for the whole
// sequence; the kernel is sequential in t. Keeping a row in at most a few
// lanes is what makes a token step cheap: the two row dot products reduce over
// TPR lanes instead of a full wave. Each row is read before it is written by
// the threads that own it, so an initial_state aliasing final_state is safe.
// With cuSeqlens, request b owns tokens [cu[b], cu[b+1]) of a single packed
// token axis and seqLenArg is unused; a range outside [0, totalTokens] is
// treated as empty so the state passes through.
//
// Blocks are small so that a decode step, which is one pass over the fp32
// state, spreads over more CUs: a 256-thread block covers a whole dv = 128
// head, so the grid had only one block per head. Every row's arithmetic is
// unchanged.
//
// kGgml is GGML's form of the same recurrence: q and k as given (normed by
// the graph), the gate exp(g) of a raw log gate, beta as given, the state
// written after every token whose snapshot is kept. The packed form takes an
// empty PackedForm and reads its gates at decayStride and betaStride.
constexpr int kRecurrentBlockSize = 64;

// decay and beta are G (float, or __half for f16 gates) read at
// tok * decayStride + hv and tok * betaStride + hv, so they may be strided
// views of a wider tensor; GGML's form passes Hv.
template <typename T, int DK, bool kGgml = false, typename G = float>
__global__ void __launch_bounds__(kRecurrentBlockSize) gatedDeltaNetRecurrentKernel(
    const T *__restrict__ qkv, const G *__restrict__ decay,
    const G *__restrict__ beta, const float *initialState,
    const float *__restrict__ aLog, const float *__restrict__ dtBias,
    T *__restrict__ output, float *finalState, int seqLenArg, int numHeadsQk,
    int numHeadsV, int headSizeV, float scale, const int *cuSeqlens,
    int totalTokens, FormOf<kGgml> ggml, int decayStride, int betaStride) {
  constexpr int kTpr = DK >= 64 ? DK / 64 : 1;
  constexpr int kE = DK / kTpr;
  constexpr int kRowsPerBlock = kRecurrentBlockSize / kTpr;
  constexpr int kQkPerLane = DK / kLanes;
  const int rowGroups = (headSizeV + kRowsPerBlock - 1) / kRowsPerBlock;
  const int rowGroup = static_cast<int>(blockIdx.x) % rowGroups;
  const int hv = (static_cast<int>(blockIdx.x) / rowGroups) % numHeadsV;
  const int b = static_cast<int>(blockIdx.x) / (rowGroups * numHeadsV);
  int seqLen = seqLenArg;
  int64_t tokBase = static_cast<int64_t>(b) * seqLenArg;
  if (cuSeqlens != nullptr) {
    const int start = cuSeqlens[b];
    const int end = cuSeqlens[b + 1];
    const bool valid = start >= 0 && end >= start && end <= totalTokens;
    tokBase = valid ? start : 0;
    seqLen = valid ? end - start : 0;
  }
  const int hq = kGgml ? hv % numHeadsQk : hv * numHeadsQk / numHeadsV;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kLanes;
  const bool leadWave = tid < kLanes;
  const int part = tid % kTpr;
  const int v = rowGroup * kRowsPerBlock + tid / kTpr;
  const bool active = v < headSizeV;

  __shared__ float qs[DK];
  __shared__ float ks[DK];
  __shared__ float gateScale;
  __shared__ float betaScalar;

  const int64_t packed = static_cast<int64_t>(2) * numHeadsQk * DK +
                         static_cast<int64_t>(numHeadsV) * headSizeV;
  const int64_t vOffset = static_cast<int64_t>(2) * numHeadsQk * DK +
                          static_cast<int64_t>(hv) * headSizeV;
  const int64_t rowState =
      ((static_cast<int64_t>(b) * numHeadsV + hv) * headSizeV + v) * DK +
      part * kE;
  float headDecay = 0.0f;
  float headBias = 0.0f;
  if constexpr (!kGgml) {
    headDecay = -expf(aLog[hv]);
    headBias = dtBias[hv];
  }

  float s[kE];
#pragma unroll
  for (int i = 0; i < kE; ++i) {
    s[i] = active ? initialState[rowState + i] : 0.0f;
  }

  // The step is latency-bound, so token t+1's inputs are fetched while token
  // t is being computed.
  float qv[kQkPerLane];
  float kv[kQkPerLane];
  float rawDecay = 0.0f;
  float rawBeta = 0.0f;
  float vNext = 0.0f;
  auto load = [&](int t) {
    const int64_t tok = tokBase + t;
    if constexpr (kGgml) {
      if (leadWave) {
        const float *qh = ggml.q + (tok * numHeadsQk + hq) * DK;
        const float *kh = ggml.k + (tok * numHeadsQk + hq) * DK;
#pragma unroll
        for (int e = 0; e < kQkPerLane; ++e) {
          qv[e] = qh[lane + e * kLanes];
          kv[e] = kh[lane + e * kLanes];
        }
        if (lane == 0) {
          rawDecay = toF32(decay[tok * decayStride + hv]);
          rawBeta = toF32(beta[tok * betaStride + hv]);
        }
      }
      vNext = active ? ggml.v[(tok * numHeadsV + hv) * headSizeV + v] : 0.0f;
    } else {
      const T *row = qkv + tok * packed;
      if (leadWave) {
        const T *qh = row + static_cast<int64_t>(hq) * DK;
        const T *kh = row + static_cast<int64_t>(numHeadsQk + hq) * DK;
#pragma unroll
        for (int e = 0; e < kQkPerLane; ++e) {
          qv[e] = toF32(qh[lane + e * kLanes]);
          kv[e] = toF32(kh[lane + e * kLanes]);
        }
        if (lane == 0) {
          rawDecay = toF32(decay[tok * decayStride + hv]);
          rawBeta = toF32(beta[tok * betaStride + hv]);
        }
      }
      vNext = active ? toF32(row[vOffset + v]) : 0.0f;
    }
  };
  if (seqLen > 0) {
    load(0);
  }

  for (int t = 0; t < seqLen; ++t) {
    if (leadWave) {
      if constexpr (kGgml) {
#pragma unroll
        for (int e = 0; e < kQkPerLane; ++e) {
          qs[lane + e * kLanes] = qv[e];
          ks[lane + e * kLanes] = kv[e];
        }
        if (lane == 0) {
          gateScale = expf(rawDecay);
          betaScalar = rawBeta;
        }
      } else {
        float qq = 0.0f;
        float kk = 0.0f;
#pragma unroll
        for (int e = 0; e < kQkPerLane; ++e) {
          qq += qv[e] * qv[e];
          kk += kv[e] * kv[e];
        }
        const float qn = rsqrtf(groupSum<kLanes>(qq) + 1e-12f);
        const float kn = rsqrtf(groupSum<kLanes>(kk) + 1e-12f);
#pragma unroll
        for (int e = 0; e < kQkPerLane; ++e) {
          qs[lane + e * kLanes] = qv[e] * qn;
          ks[lane + e * kLanes] = kv[e] * kn;
        }
        if (lane == 0) {
          gateScale = expf(headDecay * softplus(rawDecay + headBias));
          betaScalar = 1.0f / (1.0f + expf(-rawBeta));
        }
      }
    }
    const float vCur = vNext;
    __syncthreads();
    if (t + 1 < seqLen) {
      load(t + 1);
    }

    const float a = gateScale;
    const float* kRow = ks + part * kE;
    const float* qRow = qs + part * kE;
    float r = 0.0f;
#pragma unroll
    for (int i = 0; i < kE; ++i) {
      s[i] *= a;
      r += s[i] * kRow[i];
    }
    r = groupSum<kTpr>(r);
    const float delta = betaScalar * (vCur - r);
    float o = 0.0f;
#pragma unroll
    for (int i = 0; i < kE; ++i) {
      s[i] += kRow[i] * delta;
      o += s[i] * qRow[i];
    }
    o = groupSum<kTpr>(o);
    if (active && part == 0) {
      const int64_t tok = tokBase + t;
      output[(tok * numHeadsV + hv) * headSizeV + v] = fromF32<T>(scale * o);
    }
    if constexpr (kGgml) {
      // Slot n is the state n tokens back from the step's last.
      const int slot = seqLen - 1 - t;
      if (active && slot < ggml.snapshots) {
        float *snapshot = ggml.states + slot * ggml.stateStride + rowState;
#pragma unroll
        for (int i = 0; i < kE; ++i) {
          snapshot[i] = s[i];
        }
      }
    }
    __syncthreads();
  }

  if constexpr (!kGgml) {
    if (active) {
#pragma unroll
      for (int i = 0; i < kE; ++i) {
        finalState[rowState + i] = s[i];
      }
    }
  }
}

typedef float gdnFloat8 __attribute__((ext_vector_type(8)));
#if HIPDNN_HAS_WMMA
typedef _Float16 gdnHalfFrag
    __attribute__((ext_vector_type(HIPDNN_WMMA_FRAG_ELEMS)));
#endif
typedef _Float16 gdnHalf4 __attribute__((ext_vector_type(4)));

constexpr int kChunk = 32;
constexpr int kSliceV = 32;
constexpr int kChunkDk = 128;
constexpr int kWt = 16;
constexpr int kRawStride = kChunkDk + 8;
constexpr int kTileStride = kChunk + 4;
// Shorter sequences run faster on the recurrent kernel.
constexpr int kChunkedMinSeqLen = 16;

__device__ __forceinline__ int gdnAccRow(int pr, int e) {
#if HIPDNN_HAS_WMMA
  return hipdnn_wmma_acc_row(pr, e);
#else
  return e * 2 + pr;
#endif
}

// acc += A B on one 16x16x16 tile; a(m, kk) and b(kk, n) are in tile
// coordinates. A split operand enters as fp16 hi + lo (the lo * lo term is
// dropped), which keeps about 22 bits of its fp32 mantissa.
template <bool kSplitA, bool kSplitB, typename FA, typename FB>
__device__ __forceinline__ void gdnMma(gdnFloat8 &acc, int lane, FA a, FB b) {
  const int ln = lane % kWt;
  const int pr = lane / kWt;
#if HIPDNN_HAS_WMMA
  const int kOff = hipdnn_wmma_k_off(pr);
  gdnHalfFrag aHi;
  gdnHalfFrag aLo;
  gdnHalfFrag bHi;
  gdnHalfFrag bLo;
#pragma unroll
  for (int e = 0; e < HIPDNN_WMMA_FRAG_ELEMS; ++e) {
    const float av = a(ln, kOff + e);
    const float bv = b(kOff + e, ln);
    aHi[e] = static_cast<_Float16>(av);
    bHi[e] = static_cast<_Float16>(bv);
    if constexpr (kSplitA) {
      aLo[e] = static_cast<_Float16>(av - static_cast<float>(aHi[e]));
    }
    if constexpr (kSplitB) {
      bLo[e] = static_cast<_Float16>(bv - static_cast<float>(bHi[e]));
    }
  }
  acc = HIPDNN_WMMA_F32_16X16X16_F16(aHi, bHi, acc);
  if constexpr (kSplitB) {
    acc = HIPDNN_WMMA_F32_16X16X16_F16(aHi, bLo, acc);
  }
  if constexpr (kSplitA) {
    acc = HIPDNN_WMMA_F32_16X16X16_F16(aLo, bHi, acc);
  }
#else
  (void)acc;
  (void)ln;
  (void)pr;
  (void)a;
  (void)b;
  __builtin_trap();
#endif
}

// Chunked (WY) form of the same recurrence, one block per (batch, value head,
// kSliceV-row slice of the state). Per chunk of kChunk tokens, with G the
// in-chunk cumulative log decay and S0 the chunk-start state [dv, dk]:
//   A = strictLower(beta_i e^{G_i-G_j} k_i.k_j),  T = (I + A)^-1
//   U = T (beta v - beta e^G (S0 k))               (the per-token deltas)
//   O = scale (e^G (S0 q) + lower(e^{G_i-G_j} q_i.k_j) U)
//   S = e^{G_last} S0 + sum_j e^{G_last-G_j} u_j k_j^T
// Products run on the matrix cores with fp32 accumulation. q and k enter as
// their raw fp16 inputs (the L2 norms are applied in fp32 afterwards); fp32
// operands are split into fp16 hi + lo, so they must stay inside the fp16
// range. |T_ij| <= 1 (T_ij is -beta_i k_j^T (a product of contractions) k_i)
// and |P_ij| <= 1; the state, R and U are bounded by the magnitudes of
// initial_state and v. The state stays in fp32 accumulators for the whole
// sequence. Each block reads its own state slice before writing it, so
// initial_state may alias final_state. With cuSeqlens, request b owns tokens
// [cu[b], cu[b+1]) of one packed token axis, as in the recurrent kernel; an
// empty or out-of-range request passes its state through unchanged.
__global__ void __launch_bounds__(kBlockSize) gatedDeltaNetChunkedKernel(
    const __half *__restrict__ qkv, const float *__restrict__ decay,
    const float *__restrict__ beta, const float *initialState,
    const float *__restrict__ aLog, const float *__restrict__ dtBias,
    __half *__restrict__ output, float *finalState, int seqLen,
    int numHeadsQk, int numHeadsV, int headSizeV, float scale,
    const int *cuSeqlens, int totalTokens) {
  constexpr int DK = kChunkDk;
  constexpr int kWaves = kBlockSize / kLanes;
  constexpr int kTokensPerWave = kChunk / kWaves;
  constexpr int kStateTiles = (kSliceV / kWt) * (DK / kWt) / kWaves;
  const int slices = headSizeV / kSliceV;
  const int slice = static_cast<int>(blockIdx.x) % slices;
  const int hv = (static_cast<int>(blockIdx.x) / slices) % numHeadsV;
  const int b = static_cast<int>(blockIdx.x) / (slices * numHeadsV);
  int64_t tokBase = static_cast<int64_t>(b) * seqLen;
  if (cuSeqlens != nullptr) {
    const int start = cuSeqlens[b];
    const int end = cuSeqlens[b + 1];
    const bool valid = start >= 0 && end >= start && end <= totalTokens;
    tokBase = valid ? start : 0;
    seqLen = valid ? end - start : 0;
  }
  const int hq = hv * numHeadsQk / numHeadsV;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % kLanes;
  const int wave = tid / kLanes;
  const int ln = lane % kWt;
  const int pr = lane / kWt;
  const int side = wave / 4;
  const int ti = (wave % 4) / 2;
  const int tc = (wave % 4) % 2;

  __shared__ __align__(16) _Float16 kRaw[kChunk][kRawStride];
  __shared__ __align__(16) _Float16 qRaw[kChunk][kRawStride];
  __shared__ __align__(16) _Float16 sHi[kSliceV][kRawStride];
  __shared__ __align__(16) _Float16 sLo[kSliceV][kRawStride];
  __shared__ __align__(16) float aTri[kChunk][kTileStride];
  __shared__ __align__(16) float pTri[kChunk][kTileStride];
  __shared__ __align__(16) float rT[kSliceV][kTileStride];
  __shared__ __align__(16) float uT[kSliceV][kTileStride];
  __shared__ float kNorm[kChunk];
  __shared__ float qNorm[kChunk];
  __shared__ float wLast[kChunk];

  const int64_t packed = static_cast<int64_t>(2) * numHeadsQk * DK +
                         static_cast<int64_t>(numHeadsV) * headSizeV;
  const int64_t vOffset = static_cast<int64_t>(2) * numHeadsQk * DK +
                          static_cast<int64_t>(hv) * headSizeV +
                          slice * kSliceV;
  const float headDecay = -expf(aLog[hv]);
  const float headBias = dtBias[hv];
  const int64_t stateBase =
      ((static_cast<int64_t>(b) * numHeadsV + hv) * headSizeV +
       slice * kSliceV) *
      DK;

  gdnFloat8 sAcc[kStateTiles];
  auto storeStateCopy = [&](int q) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int v = (wave / 4) * kWt + gdnAccRow(pr, e);
      const int k = ((wave % 4) * kStateTiles + q) * kWt + ln;
      const _Float16 hi = static_cast<_Float16>(sAcc[q][e]);
      sHi[v][k] = hi;
      sLo[v][k] = static_cast<_Float16>(sAcc[q][e] - static_cast<float>(hi));
    }
  };
#pragma unroll
  for (int q = 0; q < kStateTiles; ++q) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int v = (wave / 4) * kWt + gdnAccRow(pr, e);
      const int k = ((wave % 4) * kStateTiles + q) * kWt + ln;
      sAcc[q][e] = initialState[stateBase + static_cast<int64_t>(v) * DK + k];
    }
    storeStateCopy(q);
  }

  gdnHalf4 pq[kTokensPerWave];
  gdnHalf4 pk[kTokensPerWave];
  float pDecay;
  float pBeta;
  float pv[8];
  auto prefetch = [&](int t0) {
    const int n = min(kChunk, seqLen - t0);
#pragma unroll
    for (int j = 0; j < kTokensPerWave; ++j) {
      const int c = wave + j * kWaves;
      pq[j] = gdnHalf4{};
      pk[j] = gdnHalf4{};
      if (c < n) {
        const int64_t tok = tokBase + t0 + c;
        const __half *rowPtr = qkv + tok * packed;
        pq[j] = *reinterpret_cast<const gdnHalf4 *>(
            rowPtr + static_cast<int64_t>(hq) * DK + lane * 4);
        pk[j] = *reinterpret_cast<const gdnHalf4 *>(
            rowPtr + static_cast<int64_t>(numHeadsQk + hq) * DK + lane * 4);
      }
    }
    // Unconditional loads from a clamped row, masked only when consumed: a
    // per-lane guard here would make each load wait for the previous one.
    const int64_t gateTok = tokBase + t0 + min(lane, n - 1);
    pDecay = decay[gateTok * numHeadsV + hv];
    pBeta = beta[gateTok * numHeadsV + hv];
    if (side == 0) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int i = ti * kWt + gdnAccRow(pr, e);
        const int64_t tok = tokBase + t0 + min(i, n - 1);
        pv[e] = __half2float(qkv[tok * packed + vOffset + tc * kWt + ln]);
      }
    }
  };
  // prefetch clamps rows to [0, n - 1]; an empty request has no row to read.
  if (seqLen > 0) {
    prefetch(0);
  }

  for (int t0 = 0; t0 < seqLen; t0 += kChunk) {
    const int n = min(kChunk, seqLen - t0);

#pragma unroll
    for (int j = 0; j < kTokensPerWave; ++j) {
      const int c = wave + j * kWaves;
      const gdnHalf4 qh = pq[j];
      const gdnHalf4 kh = pk[j];
      float qq = 0.0f;
      float kk = 0.0f;
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        qq += static_cast<float>(qh[e]) * static_cast<float>(qh[e]);
        kk += static_cast<float>(kh[e]) * static_cast<float>(kh[e]);
      }
      qq = groupSum<kLanes>(qq);
      kk = groupSum<kLanes>(kk);
      *reinterpret_cast<gdnHalf4 *>(&qRaw[c][lane * 4]) = qh;
      *reinterpret_cast<gdnHalf4 *>(&kRaw[c][lane * 4]) = kh;
      if (lane == 0) {
        qNorm[c] = c < n ? rsqrtf(qq + 1e-12f) : 0.0f;
        kNorm[c] = c < n ? rsqrtf(kk + 1e-12f) : 0.0f;
      }
    }
    const bool laneValid = lane < n;
    const float gTok =
        laneValid ? headDecay * softplus(pDecay + headBias) : 0.0f;
    const float betaTok = laneValid ? 1.0f / (1.0f + expf(-pBeta)) : 0.0f;
    float vReg[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int i = ti * kWt + gdnAccRow(pr, e);
      vReg[e] = side == 0 && i < n ? pv[e] : 0.0f;
    }
    __syncthreads();
    if (t0 + kChunk < seqLen) {
      prefetch(t0 + kChunk);
    }

    float gCum = gTok;
#pragma unroll
    for (int off = 1; off < kLanes; off <<= 1) {
      const float y = __shfl_up(gCum, off, kLanes);
      if (lane >= off) {
        gCum += y;
      }
    }
    const float gLast = __shfl(gCum, kChunk - 1, kLanes);
    if (wave == 0) {
      wLast[lane] = __expf(gLast - gCum) * kNorm[lane];
    }

    _Float16(*lhs)[kRawStride] = side == 0 ? kRaw : qRaw;
    {
      gdnFloat8 acc = {};
      if (ti >= tc) {
        for (int k0 = 0; k0 < DK; k0 += kWt) {
          gdnMma<false, false>(
              acc, lane,
              [&](int m, int kk) {
                return static_cast<float>(lhs[ti * kWt + m][k0 + kk]);
              },
              [&](int kk, int nn) {
                return static_cast<float>(kRaw[tc * kWt + nn][k0 + kk]);
              });
        }
      }
      const int j = tc * kWt + ln;
      const float gj = __shfl(gCum, j, kLanes);
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int i = ti * kWt + gdnAccRow(pr, e);
        const float gi = __shfl(gCum, i, kLanes);
        const float bi = __shfl(betaTok, i, kLanes);
        if (side == 0) {
          aTri[i][j] = j < i ? bi * __expf(gi - gj) * kNorm[i] * kNorm[j] *
                                   acc[e]
                             : 0.0f;
        } else {
          pTri[i][j] =
              j <= i ? __expf(gi - gj) * qNorm[i] * kNorm[j] * acc[e] : 0.0f;
        }
      }
    }
    gdnFloat8 oAcc = {};
    {
      gdnFloat8 acc = {};
      for (int k0 = 0; k0 < DK; k0 += kWt) {
        auto aOp = [&](int m, int kk) {
          return static_cast<float>(lhs[ti * kWt + m][k0 + kk]);
        };
        gdnMma<false, false>(acc, lane, aOp, [&](int kk, int nn) {
          return static_cast<float>(sHi[tc * kWt + nn][k0 + kk]);
        });
        gdnMma<false, false>(acc, lane, aOp, [&](int kk, int nn) {
          return static_cast<float>(sLo[tc * kWt + nn][k0 + kk]);
        });
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int i = ti * kWt + gdnAccRow(pr, e);
        const float eg = __expf(__shfl(gCum, i, kLanes));
        const float bi = __shfl(betaTok, i, kLanes);
        if (side == 0) {
          rT[tc * kWt + ln][i] = bi * (vReg[e] - eg * kNorm[i] * acc[e]);
        } else {
          oAcc[e] = eg * qNorm[i] * acc[e];
        }
      }
    }
    __syncthreads();

    if (wave == 0) {
      float tcol[kChunk];
#pragma unroll
      for (int i = 0; i < kChunk; ++i) {
        float acc = i == lane ? 1.0f : 0.0f;
#pragma unroll
        for (int j = 0; j < i; ++j) {
          acc -= aTri[i][j] * tcol[j];
        }
        tcol[i] = acc;
      }
#pragma unroll
      for (int i = 0; i < kChunk; ++i) {
        aTri[i][lane] = tcol[i];
      }
    }
    __syncthreads();

    if (side == 0) {
      gdnFloat8 acc = {};
      for (int tj = 0; tj <= ti; ++tj) {
        gdnMma<true, true>(
            acc, lane,
            [&](int m, int kk) { return aTri[ti * kWt + m][tj * kWt + kk]; },
            [&](int kk, int nn) { return rT[tc * kWt + nn][tj * kWt + kk]; });
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        uT[tc * kWt + ln][ti * kWt + gdnAccRow(pr, e)] = acc[e];
      }
    }
    __syncthreads();

    if (side == 1) {
      for (int tj = 0; tj <= ti; ++tj) {
        gdnMma<true, true>(
            oAcc, lane,
            [&](int m, int kk) { return pTri[ti * kWt + m][tj * kWt + kk]; },
            [&](int kk, int nn) { return uT[tc * kWt + nn][tj * kWt + kk]; });
      }
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int i = ti * kWt + gdnAccRow(pr, e);
        if (i < n) {
          const int64_t tok = tokBase + t0 + i;
          output[(tok * numHeadsV + hv) * headSizeV + slice * kSliceV +
                 tc * kWt + ln] = __float2half(scale * oAcc[e]);
        }
      }
    }

    const float eLast = __expf(gLast);
#pragma unroll
    for (int q = 0; q < kStateTiles; ++q) {
      sAcc[q] *= eLast;
      const int kBase = ((wave % 4) * kStateTiles + q) * kWt;
      for (int jt = 0; jt < kChunk / kWt; ++jt) {
        gdnMma<true, false>(
            sAcc[q], lane,
            [&](int m, int kk) {
              const int j = jt * kWt + kk;
              return uT[(wave / 4) * kWt + m][j] * wLast[j];
            },
            [&](int kk, int nn) {
              return static_cast<float>(kRaw[jt * kWt + kk][kBase + nn]);
            });
      }
      storeStateCopy(q);
    }
    __syncthreads();
  }

#pragma unroll
  for (int q = 0; q < kStateTiles; ++q) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int v = (wave / 4) * kWt + gdnAccRow(pr, e);
      const int k = ((wave % 4) * kStateTiles + q) * kWt + ln;
      finalState[stateBase + static_cast<int64_t>(v) * DK + k] = sAcc[q][e];
    }
  }
}

// The chunked kernel runs on gfx11 and gfx12. gfx117x (gfx12-style WMMA on a
// gfx11 number) has not been run with it and, like devices without WMMA, keeps
// the recurrent kernel. gcnArchName may carry feature suffixes ("gfx1151:xnack-").
bool chunkedDevice() {
  constexpr int kMaxCachedDevices = 16;
  // 0 == not probed yet, 1 == no, 2 == yes.
  static int cached[kMaxCachedDevices] = {};
  auto probe = [](int d) {
    hipDeviceProp_t p;
    if (hipGetDeviceProperties(&p, d) != hipSuccess) {
      return false;
    }
    return (std::strncmp(p.gcnArchName, "gfx11", 5) == 0 &&
            std::strncmp(p.gcnArchName, "gfx117", 6) != 0) ||
           std::strncmp(p.gcnArchName, "gfx12", 5) == 0;
  };
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0) {
    return false;
  }
  if (dev >= kMaxCachedDevices) {
    return probe(dev);
  }
  if (cached[dev] == 0) {
    cached[dev] = probe(dev) ? 2 : 1;
  }
  return cached[dev] == 2;
}

hipError_t launchChunked(hipStream_t stream, const void *qkv,
                         const float *decay, const float *beta,
                         const float *initialState, const float *aLog,
                         const float *dtBias, void *output, float *finalState,
                         int batch, int seqLen, int numHeadsQk, int numHeadsV,
                         int headSizeV, float scale,
                         const int *cuSeqlens = nullptr, int totalTokens = 0) {
  const dim3 grid(
      static_cast<unsigned>(batch * numHeadsV * (headSizeV / kSliceV)));
  hipLaunchKernelGGL(gatedDeltaNetChunkedKernel, grid, dim3(kBlockSize), 0,
                     stream, static_cast<const __half *>(qkv), decay, beta,
                     initialState, aLog, dtBias, static_cast<__half *>(output),
                     finalState, seqLen, numHeadsQk, numHeadsV, headSizeV,
                     scale, cuSeqlens, totalTokens);
  return hipGetLastError();
}

template <typename T, int DK, typename G = float>
hipError_t launchRecurrent(hipStream_t stream, const void *qkv,
                           const G *decay, const G *beta,
                           const float *initialState, const float *aLog,
                           const float *dtBias, void *output, float *finalState,
                           int batch, int seqLen, int numHeadsQk,
                           int numHeadsV, int headSizeV, float scale,
                           const int *cuSeqlens = nullptr,
                           int totalTokens = 0, int decayStride = 0,
                           int betaStride = 0) {
  constexpr int kTpr = DK >= 64 ? DK / 64 : 1;
  constexpr int kRowsPerBlock = kRecurrentBlockSize / kTpr;
  const int rowGroups = (headSizeV + kRowsPerBlock - 1) / kRowsPerBlock;
  const dim3 grid(static_cast<unsigned>(batch * numHeadsV * rowGroups));
  (void)hipGetLastError();
  hipLaunchKernelGGL((gatedDeltaNetRecurrentKernel<T, DK, false, G>), grid,
                     dim3(kRecurrentBlockSize), 0, stream,
                     static_cast<const T *>(qkv),
                     decay, beta, initialState, aLog, dtBias,
                     static_cast<T *>(output), finalState, seqLen, numHeadsQk,
                     numHeadsV, headSizeV, scale, cuSeqlens, totalTokens,
                     PackedForm{}, decayStride > 0 ? decayStride : numHeadsV,
                     betaStride > 0 ? betaStride : numHeadsV);
  return hipGetLastError();
}

// Copies f16 decay and beta, read at token stride gateStride, to contiguous
// f32 [T, Hv] for the chunked kernel.
__global__ void gatedDeltaNetUnpackGatesKernel(const __half *__restrict__ decay,
                                               const __half *__restrict__ beta,
                                               float *__restrict__ decayOut,
                                               float *__restrict__ betaOut,
                                               int total, int numHeadsV,
                                               int gateStride) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= total) {
    return;
  }
  const int64_t at = static_cast<int64_t>(i / numHeadsV) * gateStride +
                     i % numHeadsV;
  decayOut[i] = __half2float(decay[at]);
  betaOut[i] = __half2float(beta[at]);
}

// The chunked kernel also serves a ragged batch (cuSeqlens set). The host
// cannot see per-request lengths, so the mean length selects it; a short
// request inside a chunked launch is still exact, only less efficient.
template <typename T>
hipError_t dispatchHeadSize(hipStream_t stream, int64_t headSizeQk,
                            const void *qkv, const float *decay,
                            const float *beta, const int *cuSeqlens,
                            const float *initialState, const float *aLog,
                            const float *dtBias, void *output,
                            float *finalState, int totalTokens, int batch,
                            int seqLen, int numHeadsQk, int numHeadsV,
                            int headSizeV, float scale) {
  switch (headSizeQk) {
  case 32:
    return launchRecurrent<T, 32>(stream, qkv, decay, beta, initialState,
                                  aLog, dtBias, output, finalState, batch,
                                  seqLen, numHeadsQk, numHeadsV, headSizeV,
                                  scale, cuSeqlens, totalTokens);
  case 64:
    return launchRecurrent<T, 64>(stream, qkv, decay, beta, initialState,
                                  aLog, dtBias, output, finalState, batch,
                                  seqLen, numHeadsQk, numHeadsV, headSizeV,
                                  scale, cuSeqlens, totalTokens);
  case 128:
    if constexpr (std::is_same<T, __half>::value) {
      if (seqLen >= kChunkedMinSeqLen && headSizeV % kSliceV == 0 &&
          chunkedDevice()) {
        return launchChunked(stream, qkv, decay, beta, initialState, aLog,
                             dtBias, output, finalState, batch, seqLen,
                             numHeadsQk, numHeadsV, headSizeV, scale,
                             cuSeqlens, totalTokens);
      }
    }
    return launchRecurrent<T, 128>(stream, qkv, decay, beta, initialState,
                                   aLog, dtBias, output, finalState, batch,
                                   seqLen, numHeadsQk, numHeadsV, headSizeV,
                                   scale, cuSeqlens, totalTokens);
  case 256:
    return launchRecurrent<T, 256>(stream, qkv, decay, beta, initialState,
                                   aLog, dtBias, output, finalState, batch,
                                   seqLen, numHeadsQk, numHeadsV, headSizeV,
                                   scale, cuSeqlens, totalTokens);
  default:
    return hipErrorInvalidValue;
  }
}

// The recurrent kernel over f16 decay and beta read at token stride
// gateStride.
template <typename T>
hipError_t dispatchRecurrentF16Gates(
    hipStream_t stream, int64_t headSizeQk, const void *qkv,
    const __half *decay, const __half *beta, const int *cuSeqlens,
    const float *initialState, const float *aLog, const float *dtBias,
    void *output, float *finalState, int totalTokens, int batch, int seqLen,
    int numHeadsQk, int numHeadsV, int headSizeV, float scale,
    int gateStride) {
#define GDN_F16_GATE_CASE(DK)                                                  \
  case DK:                                                                     \
    return launchRecurrent<T, DK, __half>(                                     \
        stream, qkv, decay, beta, initialState, aLog, dtBias, output,          \
        finalState, batch, seqLen, numHeadsQk, numHeadsV, headSizeV, scale,    \
        cuSeqlens, totalTokens, gateStride, gateStride);
  switch (headSizeQk) {
    GDN_F16_GATE_CASE(32)
    GDN_F16_GATE_CASE(64)
    GDN_F16_GATE_CASE(128)
    GDN_F16_GATE_CASE(256)
  default:
    return hipErrorInvalidValue;
  }
#undef GDN_F16_GATE_CASE
}

} // namespace

extern "C" HIP_KERNEL_API int hip_varlen_causal_conv_updates(
    void *stream, const void *input, const void *weight, const int32_t *cu,
    const void *bias, const void *past, const int32_t *counts, void *output,
    void *present, void *updates, int tokens, int batch, int channels,
    int capacity, void *errorFlag) {
  auto hipStream = static_cast<hipStream_t>(stream);
  auto *error = static_cast<int *>(errorFlag);
  (void)hipGetLastError();
  hipLaunchKernelGGL(validateCaptureLengths, dim3((batch + 255) / 256),
                     dim3(256), 0, hipStream, cu, tokens, batch, error);
  auto status = hipGetLastError();
  if (status != hipSuccess)
    return status;
  hipLaunchKernelGGL(captureCausalConv,
                     dim3((channels + 255) / 256, batch), dim3(256), 0, hipStream,
                     static_cast<const __half *>(input),
                     static_cast<const __half *>(weight), cu,
                     static_cast<const __half *>(bias),
                     static_cast<const __half *>(past), counts,
                     static_cast<__half *>(output), static_cast<__half *>(present),
                     static_cast<__half *>(updates), channels, capacity, error);
  return hipGetLastError();
}

extern "C" HIP_KERNEL_API int hip_varlen_gated_delta_net_updates(
    void *stream, const void *qkv, const int32_t *cu, const float *decay,
    const float *beta, const float *past, const float *aLog,
    const float *dtBias, const int32_t *counts, const int32_t *activity,
    void *output, float *present, float *updates, int tokens, int batch,
    int keyHeads, int valueHeads, int capacity, float scale, void *errorFlag) {
  auto hipStream = static_cast<hipStream_t>(stream);
  auto *error = static_cast<int *>(errorFlag);
  (void)hipGetLastError();
  hipLaunchKernelGGL(validateCaptureLengths, dim3((batch + 255) / 256),
                     dim3(256), 0, hipStream, cu, tokens, batch, error);
  auto status = hipGetLastError();
  if (status != hipSuccess)
    return status;
  int device, wave;
  if ((status = hipGetDevice(&device)) != hipSuccess ||
      (status = hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize, device)) != hipSuccess)
    return status;
  hipLaunchKernelGGL(captureGatedDelta,
                     dim3(128 * wave / kBlockSize, valueHeads, batch),
                     dim3(kBlockSize), 0, hipStream,
                     static_cast<const __half *>(qkv), cu, decay, beta, past,
                     aLog, dtBias, counts, activity, static_cast<__half *>(output),
                     present, updates, keyHeads, valueHeads, capacity, scale, error);
  return hipGetLastError();
}

extern "C" HIP_KERNEL_API int hip_gated_delta_net_state_replay(
    void *stream, const float *source, const float *capsule,
    const float *destination, float *output, const int64_t *metadata,
    int64_t sourceCount, int64_t capsuleCount, int64_t outputCount,
    void *errorFlag) {
  if (!stream || !source || !capsule || !destination || !output || !metadata ||
      !errorFlag || sourceCount <= 0 || capsuleCount <= 0 || outputCount <= 0 ||
      outputCount > INT32_MAX)
    return hipErrorInvalidValue;
  auto hipStream = static_cast<hipStream_t>(stream);
  auto *error = static_cast<int *>(errorFlag);
  (void)hipGetLastError();
  hipLaunchKernelGGL(validateReplay, dim3(1), dim3(1), 0, hipStream, metadata,
                     sourceCount, capsuleCount, outputCount, source, capsule,
                     destination, output, error);
  auto status = hipGetLastError();
  if (status != hipSuccess)
    return status;
  hipLaunchKernelGGL(replayGatedDelta, dim3((outputCount + 255) / 256),
                     dim3(256), 0, hipStream, source, capsule, destination,
                     output, outputCount, metadata, error);
  return hipGetLastError();
}

extern "C" int hip_gated_delta_net(
    void *stream, const void *qkv, const void *decay_v, const void *beta_v,
    const void *cumulative_sequence_length, const float *initial_state,
    const float *a_log, const float *dt_bias, void *output, float *final_state,
    int64_t total_tokens, int64_t batch, int64_t num_heads_qk,
    int64_t num_heads_v, int64_t head_size_qk, int64_t head_size_v, float scale,
    int element_size_bytes, int gate_f16, int64_t gate_stride,
    void *gate_scratch) {
  const float *decay = static_cast<const float *>(decay_v);
  const float *beta = static_cast<const float *>(beta_v);
  if (!qkv || !decay || !beta || !initial_state || !a_log || !dt_bias ||
      !output || !final_state) {
    fprintf(stderr, "[custom_kernels] hip_gated_delta_net: null pointer\n");
    return -1;
  }
  if (batch <= 0 || total_tokens <= 0 || num_heads_qk <= 0 ||
      num_heads_v <= 0 || head_size_v <= 0 ||
      num_heads_v % num_heads_qk != 0 || total_tokens > INT32_MAX ||
      batch > INT32_MAX) {
    fprintf(stderr,
            "[custom_kernels] hip_gated_delta_net: invalid shape tokens=%lld "
            "batch=%lld Hqk=%lld Hv=%lld dv=%lld\n",
            (long long)total_tokens, (long long)batch, (long long)num_heads_qk,
            (long long)num_heads_v, (long long)head_size_v);
    return -1;
  }
  // Without cu every request has the same length.
  if (!cumulative_sequence_length && total_tokens % batch != 0) {
    fprintf(stderr,
            "[custom_kernels] hip_gated_delta_net: tokens=%lld is not a "
            "multiple of batch=%lld\n",
            (long long)total_tokens, (long long)batch);
    return -1;
  }
  if (head_size_qk != 32 && head_size_qk != 64 && head_size_qk != 128 &&
      head_size_qk != 256) {
    fprintf(stderr,
            "[custom_kernels] hip_gated_delta_net: head_size_qk=%lld is not "
            "one of 32, 64, 128, 256\n",
            (long long)head_size_qk);
    return -1;
  }

  hipStream_t s = static_cast<hipStream_t>(stream);
  const int *cu = static_cast<const int *>(cumulative_sequence_length);
  const int T = static_cast<int>(total_tokens);
  const int B = static_cast<int>(batch);
  const int L = T / B;
  const int Hqk = static_cast<int>(num_heads_qk);
  const int Hv = static_cast<int>(num_heads_v);
  const int Dv = static_cast<int>(head_size_v);
  hipError_t err;
  if (gate_f16) {
    if (gate_stride < num_heads_v || gate_stride > INT32_MAX) {
      fprintf(stderr,
              "[custom_kernels] hip_gated_delta_net: gate_stride=%lld < "
              "Hv=%lld\n",
              (long long)gate_stride, (long long)num_heads_v);
      return -1;
    }
    const auto *decayH = static_cast<const __half *>(decay_v);
    const auto *betaH = static_cast<const __half *>(beta_v);
    // The chunked prefill kernel reads f32 gates: unpack them into the
    // caller's scratch ([2, T, Hv] f32) and take the f32 path below. The
    // condition is dispatchHeadSize's, ragged batches (mean length) included.
    const bool chunked = element_size_bytes == 2 && head_size_qk == 128 &&
                         L >= kChunkedMinSeqLen && Dv % kSliceV == 0 &&
                         chunkedDevice();
    if (chunked && gate_scratch) {
      float *decayF = static_cast<float *>(gate_scratch);
      float *betaF = decayF + static_cast<size_t>(T) * Hv;
      const int total = T * Hv;
      hipLaunchKernelGGL(gatedDeltaNetUnpackGatesKernel,
                         dim3(static_cast<unsigned>((total + 255) / 256)),
                         dim3(256), 0, s, decayH, betaH, decayF, betaF, total,
                         Hv, static_cast<int>(gate_stride));
      decay = decayF;
      beta = betaF;
    } else if (element_size_bytes == 2 || element_size_bytes == 4) {
      err = element_size_bytes == 2
                ? dispatchRecurrentF16Gates<__half>(
                      s, head_size_qk, qkv, decayH, betaH, cu, initial_state,
                      a_log, dt_bias, output, final_state, T, B, L, Hqk, Hv,
                      Dv, scale, static_cast<int>(gate_stride))
                : dispatchRecurrentF16Gates<float>(
                      s, head_size_qk, qkv, decayH, betaH, cu, initial_state,
                      a_log, dt_bias, output, final_state, T, B, L, Hqk, Hv,
                      Dv, scale, static_cast<int>(gate_stride));
      if (err != hipSuccess) {
        fprintf(stderr,
                "[custom_kernels] hip_gated_delta_net: launch failed (%s)\n",
                hipGetErrorString(err));
        return static_cast<int>(err);
      }
      return 0;
    }
  }
  if (element_size_bytes == 2) {
    err = dispatchHeadSize<__half>(s, head_size_qk, qkv, decay, beta, cu,
                                   initial_state, a_log, dt_bias, output,
                                   final_state, T, B, L, Hqk, Hv, Dv, scale);
  } else if (element_size_bytes == 4) {
    err = dispatchHeadSize<float>(s, head_size_qk, qkv, decay, beta, cu,
                                  initial_state, a_log, dt_bias, output,
                                  final_state, T, B, L, Hqk, Hv, Dv, scale);
  } else {
    fprintf(stderr,
            "[custom_kernels] hip_gated_delta_net: unsupported "
            "element_size_bytes=%d (expect 2 or 4)\n",
            element_size_bytes);
    return -1;
  }
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_gated_delta_net: launch failed (%s)\n",
            hipGetErrorString(err));
    return static_cast<int>(err);
  }
  return 0;
}

/// GGML's GATED_DELTA_NET (llama.cpp's form): q, k [B, T, Hk, D], v [B, T,
/// Hv, D], gate and beta [B, T, Hv], the initial state [B, Hv, D, D]; `out`
/// the attention [B, T, Hv, D] and then `snapshots` states [B, Hv, D, D], the
/// newest first - or, `states` given, those slots `state_stride` floats
/// apart from it (a cache's rows); slots past the step's tokens are left as
/// they are.
extern "C" int hip_gated_delta_net_ggml(
    void *stream, const float *q, const float *k, const float *v,
    const float *gate, const float *beta, const float *initial_state,
    float *out, float *states, int64_t state_stride, int64_t batch,
    int64_t seq_len, int64_t num_heads_qk, int64_t num_heads_v,
    int64_t head_size, int64_t snapshots) {
  if (!q || !k || !v || !gate || !beta || !initial_state || !out) {
    fprintf(stderr,
            "[custom_kernels] hip_gated_delta_net_ggml: null pointer\n");
    return -1;
  }
  if (batch <= 0 || seq_len <= 0 || num_heads_qk <= 0 || num_heads_v <= 0 ||
      num_heads_v % num_heads_qk != 0 || snapshots < (states ? 0 : 1) ||
      batch * seq_len * num_heads_v > INT32_MAX) {
    fprintf(stderr,
            "[custom_kernels] hip_gated_delta_net_ggml: invalid shape "
            "batch=%lld seq_len=%lld Hk=%lld Hv=%lld K=%lld\n",
            (long long)batch, (long long)seq_len, (long long)num_heads_qk,
            (long long)num_heads_v, (long long)snapshots);
    return -1;
  }
  GgmlForm ggml;
  ggml.q = q;
  ggml.k = k;
  ggml.v = v;
  // The packed result's states, or a cache's slots.
  ggml.states =
      states ? states : out + batch * seq_len * num_heads_v * head_size;
  ggml.stateStride =
      states ? state_stride : batch * num_heads_v * head_size * head_size;
  ggml.snapshots = static_cast<int>(snapshots);
  const float scale = 1.0f / sqrtf(static_cast<float>(head_size));
  const int B = static_cast<int>(batch);
  const int L = static_cast<int>(seq_len);
  const int Hk = static_cast<int>(num_heads_qk);
  const int Hv = static_cast<int>(num_heads_v);
  const int D = static_cast<int>(head_size);
  hipStream_t s = static_cast<hipStream_t>(stream);
  const auto launch = [&](auto kernel, int dk) {
    const int tpr = dk >= 64 ? dk / 64 : 1;
    const int rowsPerBlock = kRecurrentBlockSize / tpr;
    const int rowGroups = (D + rowsPerBlock - 1) / rowsPerBlock;
    (void)hipGetLastError();
    // The packed form's arguments it does not read: its gate and beta are
    // `gate` and `beta`, its output `out`.
    hipLaunchKernelGGL(kernel, dim3(static_cast<unsigned>(B * Hv * rowGroups)),
                       dim3(kRecurrentBlockSize), 0, s, nullptr, gate, beta,
                       initial_state, nullptr, nullptr, out, nullptr, L, Hk,
                       Hv, D, scale, nullptr, 0, ggml, Hv, Hv);
    return hipGetLastError();
  };
  hipError_t err;
  switch (head_size) {
  case 32:
    err = launch(gatedDeltaNetRecurrentKernel<float, 32, true>, 32);
    break;
  case 64:
    err = launch(gatedDeltaNetRecurrentKernel<float, 64, true>, 64);
    break;
  case 128:
    err = launch(gatedDeltaNetRecurrentKernel<float, 128, true>, 128);
    break;
  case 256:
    err = launch(gatedDeltaNetRecurrentKernel<float, 256, true>, 256);
    break;
  default:
    fprintf(stderr,
            "[custom_kernels] hip_gated_delta_net_ggml: head_size=%lld is not "
            "one of 32, 64, 128, 256\n",
            (long long)head_size);
    return -1;
  }
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_gated_delta_net_ggml: launch failed (%s)\n",
            hipGetErrorString(err));
    return static_cast<int>(err);
  }
  return 0;
}
