/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * com.microsoft HyperConnectionPreMix / HyperConnectionPostMix.
 *
 * Streams are (row, branch, hidden). A flattened (..., C * H) tensor is
 * that layout with no extra transpose.
 */

#include "hip_arch_compat.h"
#include "hip_custom_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>

namespace {

__device__ inline float hc_load(const float *p) { return *p; }
__device__ inline float hc_load(const __half *p) { return __half2float(*p); }
__device__ inline void hc_store(float *p, float v) { *p = v; }
__device__ inline void hc_store(__half *p, float v) { *p = __float2half(v); }

// Match a separate fp16 elementwise node: compute in FP32, then round to the
// element type before the value is consumed again. f32 is unchanged.
template <typename T>
__device__ float hc_round(float v) {
  if constexpr (sizeof(T) == sizeof(__half))
    return __half2float(__float2half(v));
  return v;
}

template <typename T>
__device__ float hc_sigmoid(float x) {
  return hc_round<T>(1.f / (1.f + expf(-x)));
}

// Writes element k of a row quantized per 32-element group, in
// matmul_nbits_quant_act_i8_kernel's layout and with its rounding. `v` is the
// fp16-rounded value the kernel stored. The 32 lanes of an aligned lane group
// call this together for the 32 elements of one group, lane l holding element
// 32 * (k / 32) + l, so the group maximum is a 32-lane reduction.
__device__ inline void hc_quant32(float v, int64_t k, int8_t *__restrict__ a_quant,
                                  float *__restrict__ a_scale) {
  float gmax = fabsf(v);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    gmax = fmaxf(gmax, __shfl_xor(gmax, off));
  const float inv_scale = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
  const int q = max(-127, min(127, __float2int_rn(v * inv_scale)));
  const int64_t c = k >> 3;
  const int p = static_cast<int>(k & 7);
  a_quant[(p & 1) ? (c * 8 + 4 + (p >> 1)) : (c * 8 + (p >> 1))] =
      static_cast<int8_t>(q);
  if ((k & 31) == 0)
    a_scale[k >> 5] = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 1.0f;
}

// Block `b` of `nb` extra blocks reads its share of two ranges (the head of the
// next GEMV's weights and of its scales) so they are cached when it starts. The
// values feed an empty asm only to keep the loads.
__device__ inline void hc_prefetch(int64_t b, int64_t nb, const uint4 *w,
                                   int64_t wn, const uint4 *s, int64_t sn) {
  const int64_t stride = nb * blockDim.x;
  unsigned acc = 0;
  for (int64_t i = b * blockDim.x + threadIdx.x; i < wn; i += stride) {
    const uint4 v = w[i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  for (int64_t i = b * blockDim.x + threadIdx.x; i < sn; i += stride) {
    const uint4 v = s[i];
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  asm volatile("" ::"v"(acc));
}

// QUANT (fp16, hidden % 32 == 0) also writes the output quantized with
// hc_quant32: thread i owns element i, so 32 aligned lanes own one group.
template <typename T, bool QUANT = false>
__global__ void hip_hc_pre_mix_kernel(const T *__restrict__ streams,
                                      const T *__restrict__ gate,
                                      T *__restrict__ output, int64_t rows,
                                      int64_t branches, int64_t hidden,
                                      int feature_gate, int gate_sigmoid,
                                      float reduction_scale,
                                      int8_t *__restrict__ a_quant = nullptr,
                                      float *__restrict__ a_scale = nullptr) {
  int64_t n = rows * hidden;
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int64_t row = i / hidden;
  int64_t h = i - row * hidden;
  float sum = 0.f;
  for (int64_t c = 0; c < branches; ++c) {
    int64_t x_index = (row * branches + c) * hidden + h;
    int64_t g_index = feature_gate ? x_index : row * branches + c;
    float g = hc_load(gate + g_index);
    if (gate_sigmoid)
      g = hc_sigmoid<T>(g);
    sum += hc_load(streams + x_index) * g;
  }
  hc_store(output + i, sum * reduction_scale);
  if constexpr (QUANT)
    hc_quant32(hc_round<T>(sum * reduction_scale), i, a_quant, a_scale);
}

template <typename T> struct alignas(16) HcVec {
  static constexpr int kN = 16 / sizeof(T);
  T v[kN];
};

// hip_hc_pre_mix_kernel over one 16-byte chunk of hidden per thread. Every
// output element is computed exactly as the scalar kernel computes it; only
// the loads are wider and the row/column split is done once per chunk.
template <typename T>
__global__ void hip_hc_pre_mix_vec_kernel(const T *__restrict__ streams,
                                          const T *__restrict__ gate,
                                          T *__restrict__ output, int64_t rows,
                                          int64_t branches, int64_t hidden,
                                          int feature_gate, int gate_sigmoid,
                                          float reduction_scale) {
  constexpr int kN = HcVec<T>::kN;
  int64_t chunks = hidden / kN;
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * chunks)
    return;
  int64_t row = i / chunks;
  int64_t h0 = (i - row * chunks) * kN;
  float sum[kN];
#pragma unroll
  for (int k = 0; k < kN; ++k)
    sum[k] = 0.f;
  for (int64_t c = 0; c < branches; ++c) {
    int64_t x_index = (row * branches + c) * hidden + h0;
    HcVec<T> x = *reinterpret_cast<const HcVec<T> *>(streams + x_index);
    if (feature_gate) {
      HcVec<T> gv = *reinterpret_cast<const HcVec<T> *>(gate + x_index);
#pragma unroll
      for (int k = 0; k < kN; ++k) {
        float g = hc_load(&gv.v[k]);
        if (gate_sigmoid)
          g = hc_sigmoid<T>(g);
        sum[k] += hc_load(&x.v[k]) * g;
      }
    } else {
      float g = hc_load(gate + row * branches + c);
      if (gate_sigmoid)
        g = hc_sigmoid<T>(g);
#pragma unroll
      for (int k = 0; k < kN; ++k)
        sum[k] += hc_load(&x.v[k]) * g;
    }
  }
  HcVec<T> out;
#pragma unroll
  for (int k = 0; k < kN; ++k)
    hc_store(&out.v[k], sum[k] * reduction_scale);
  *reinterpret_cast<HcVec<T> *>(output + row * hidden + h0) = out;
}

inline bool hc_aligned16(const void *p) {
  return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
}

template <typename T>
__global__ void hip_hc_post_mix_kernel(const T *__restrict__ streams,
                                       const T *__restrict__ block_output,
                                       const T *__restrict__ post_mix,
                                       const T *__restrict__ stream_mix,
                                       T *__restrict__ output, int64_t rows,
                                       int64_t branches, int64_t hidden,
                                       int feature_gate) {
  int64_t n = rows * branches * hidden;
  int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  int64_t h = i % hidden;
  int64_t tmp = i / hidden;
  int64_t c = tmp % branches;
  int64_t row = tmp / branches;
  float value = 0.f;
  if (stream_mix == nullptr) {
    value = hc_load(streams + i);
  } else {
    for (int64_t source = 0; source < branches; ++source) {
      int64_t mix_index = (row * branches + source) * branches + c;
      int64_t x_index = (row * branches + source) * hidden + h;
      value += hc_load(stream_mix + mix_index) * hc_load(streams + x_index);
    }
  }
  int64_t g_index =
      feature_gate ? (row * branches + c) * hidden + h : row * branches + c;
  value += hc_load(post_mix + g_index) * hc_load(block_output + row * hidden + h);
  hc_store(output + i, value);
}

int launch_count(int64_t n, dim3 &grid) {
  constexpr int kBlock = 256;
  if (n <= 0)
    return 0;
  int64_t blocks = (n + kBlock - 1) / kBlock;
  if (blocks > 0x7fffffff)
    return -1;
  grid = dim3(static_cast<unsigned>(blocks));
  return kBlock;
}

template <typename T>
int launch_pre(hipStream_t stream, const void *streams, const void *gate,
               void *output, int64_t rows, int64_t branches, int64_t hidden,
               int feature_gate, int gate_sigmoid, float reduction_scale) {
  dim3 grid;
  // The chunked kernel launches 1/kN as many threads, which leaves a few-row
  // (decode) call on too few workgroups to hide its load latency; it pays off
  // once the scalar grid would be large.
  constexpr int kN = HcVec<T>::kN;
  constexpr int64_t kMinVecThreads = 4096;
  if (hidden % kN == 0 && rows * (hidden / kN) >= kMinVecThreads &&
      hc_aligned16(streams) && hc_aligned16(output) &&
      (!feature_gate || hc_aligned16(gate))) {
    int threads = launch_count(rows * (hidden / kN), grid);
    if (threads < 0)
      return -1;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_hc_pre_mix_vec_kernel<T>), grid,
                       dim3(threads), 0, stream,
                       static_cast<const T *>(streams),
                       static_cast<const T *>(gate), static_cast<T *>(output),
                       rows, branches, hidden, feature_gate, gate_sigmoid,
                       reduction_scale);
    return 0;
  }
  int threads = launch_count(rows * hidden, grid);
  if (threads < 0)
    return -1;
  if (threads == 0)
    return 0;
  hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_hc_pre_mix_kernel<T>), grid,
                     dim3(threads), 0, stream, static_cast<const T *>(streams),
                     static_cast<const T *>(gate), static_cast<T *>(output),
                     rows, branches, hidden, feature_gate, gate_sigmoid,
                     reduction_scale);
  return 0;
}

template <typename T>
int launch_post(hipStream_t stream, const void *streams,
                const void *block_output, const void *post_mix,
                const void *stream_mix, void *output, int64_t rows,
                int64_t branches, int64_t hidden, int feature_gate) {
  dim3 grid;
  int threads = launch_count(rows * branches * hidden, grid);
  if (threads < 0)
    return -1;
  if (threads == 0)
    return 0;
  hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_hc_post_mix_kernel<T>), grid,
                     dim3(threads), 0, stream, static_cast<const T *>(streams),
                     static_cast<const T *>(block_output),
                     static_cast<const T *>(post_mix),
                     static_cast<const T *>(stream_mix),
                     static_cast<T *>(output), rows, branches, hidden,
                     feature_gate);
  return 0;
}

template <typename T>
__device__ float hc_gate(float raw, int gate_activation) {
  if (!gate_activation)
    return raw;
  return hc_round<T>(hc_sigmoid<T>(hc_round<T>(raw / 4.f)) * 2.f);
}

// One block per (row, branch). QUANT (fp16, hidden % 32 == 0) also writes
// `normed` quantized with hc_quant32 over the flattened (branches * hidden)
// row: the store loop strides by the 256-thread block, so each aligned
// 32-lane group stores one 32-element group per iteration.
template <typename T, bool QUANT = false>
__global__ void hip_hc_post_mix_norm_kernel(
    const T *__restrict__ streams, const T *__restrict__ block_output,
    const T *__restrict__ gate, const T *__restrict__ stream_mix,
    const T *__restrict__ scale, T *__restrict__ residual, T *__restrict__ normed,
    int64_t rows, int64_t branches, int64_t hidden, int feature_gate,
    int gate_activation, float epsilon, int8_t *__restrict__ a_quant = nullptr,
    float *__restrict__ a_scale = nullptr) {
  int64_t branch_row = static_cast<int64_t>(blockIdx.x);
  if (branch_row >= rows * branches)
    return;
  int64_t row = branch_row / branches;
  int64_t c = branch_row - row * branches;
  float branch_gate = 0.f;
  if (!feature_gate)
    branch_gate = hc_gate<T>(hc_load(gate + row * branches + c), gate_activation);

  const T *block_row = block_output + row * hidden;
  const T *scale_row = scale + c * hidden;
  T *residual_row = residual + branch_row * hidden;
  T *normed_row = normed + branch_row * hidden;

  __shared__ float s_reduce[256];
  __shared__ float s_inv_rms;
  float local_sumsq = 0.f;
  for (int64_t h = threadIdx.x; h < hidden; h += blockDim.x) {
    float base = 0.f;
    if (stream_mix == nullptr) {
      base = hc_load(streams + branch_row * hidden + h);
    } else {
      for (int64_t source = 0; source < branches; ++source) {
        int64_t mix_index = (row * branches + source) * branches + c;
        int64_t x_index = (row * branches + source) * hidden + h;
        base += hc_load(stream_mix + mix_index) * hc_load(streams + x_index);
      }
    }
    float g = branch_gate;
    if (feature_gate) {
      g = hc_gate<T>(hc_load(gate + branch_row * hidden + h), gate_activation);
    }
    float y = hc_round<T>(base + g * hc_load(block_row + h));
    hc_store(residual_row + h, y);
    local_sumsq += y * y;
  }
  s_reduce[threadIdx.x] = local_sumsq;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
      s_reduce[threadIdx.x] += s_reduce[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0)
    s_inv_rms = rsqrtf(s_reduce[0] / static_cast<float>(hidden) + epsilon);
  __syncthreads();
  float inv_rms = s_inv_rms;
  for (int64_t h = threadIdx.x; h < hidden; h += blockDim.x) {
    float y = hc_load(residual_row + h);
    float v = y * inv_rms * hc_load(scale_row + h);
    hc_store(normed_row + h, v);
    if constexpr (QUANT)
      hc_quant32(hc_round<T>(v), branch_row * hidden + h, a_quant, a_scale);
  }
}

// hip_hc_post_mix_norm_kernel for a few (row, branch) pairs, as at decode: a
// 1024-thread block per pair, thread t owning h = t + 1024 j (j < IT) in
// registers through the reduction, the scale loaded with the inputs. With
// 256 threads, a decode call's few blocks run 10 dependent load rounds per
// thread at hidden 2560. The sum of squares is reduced in another order, so
// normed may differ from the 256-thread kernel's by one fp16 ulp or a few
// fp32 ulps, so its value depends on the call's row count. residual does not.
constexpr int kPostNormWideThreads = 1024;
constexpr int64_t kPostNormWideMaxBlocks = 64;

template <typename T, int IT, bool QUANT = false>
__global__ void __launch_bounds__(kPostNormWideThreads)
    hip_hc_post_mix_norm_wide_kernel(
        const T *__restrict__ streams, const T *__restrict__ block_output,
        const T *__restrict__ gate, const T *__restrict__ stream_mix,
        const T *__restrict__ scale, T *__restrict__ residual,
        T *__restrict__ normed, int64_t rows, int64_t branches, int64_t hidden,
        int feature_gate, int gate_activation, float epsilon,
        int8_t *__restrict__ a_quant = nullptr,
        float *__restrict__ a_scale = nullptr, const uint4 *pf_w = nullptr,
        int64_t pf_wn = 0, const uint4 *pf_s = nullptr, int64_t pf_sn = 0) {
  constexpr int NT = kPostNormWideThreads;
  if (static_cast<int64_t>(blockIdx.x) >= rows * branches) {
    hc_prefetch(blockIdx.x - rows * branches,
                gridDim.x - rows * branches, pf_w, pf_wn, pf_s, pf_sn);
    return;
  }
  const int64_t branch_row = static_cast<int64_t>(blockIdx.x);
  const int64_t row = branch_row / branches;
  const int64_t c = branch_row - row * branches;
  float branch_gate = 0.f;
  if (!feature_gate)
    branch_gate = hc_gate<T>(hc_load(gate + row * branches + c), gate_activation);

  const T *block_row = block_output + row * hidden;
  const T *scale_row = scale + c * hidden;
  T *residual_row = residual + branch_row * hidden;
  T *normed_row = normed + branch_row * hidden;

  float y[IT], sc[IT];
  float sumsq = 0.f;
#pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int64_t h = threadIdx.x + int64_t(NT) * j;
    y[j] = 0.f;
    sc[j] = 0.f;
    if (h < hidden) {
      sc[j] = hc_load(scale_row + h);
      float base = 0.f;
      if (stream_mix == nullptr) {
        base = hc_load(streams + branch_row * hidden + h);
      } else {
        for (int64_t source = 0; source < branches; ++source) {
          int64_t mix_index = (row * branches + source) * branches + c;
          int64_t x_index = (row * branches + source) * hidden + h;
          base += hc_load(stream_mix + mix_index) * hc_load(streams + x_index);
        }
      }
      float g = branch_gate;
      if (feature_gate)
        g = hc_gate<T>(hc_load(gate + branch_row * hidden + h), gate_activation);
      y[j] = hc_round<T>(base + g * hc_load(block_row + h));
      hc_store(residual_row + h, y[j]);
      sumsq += y[j] * y[j];
    }
  }
  for (int off = warpSize / 2; off > 0; off >>= 1)
    sumsq += __shfl_xor(sumsq, off);
  __shared__ float s_part[NT / 32];
  __shared__ float s_inv_rms;
  const int lane = threadIdx.x % warpSize;
  const int wave = threadIdx.x / warpSize;
  const int waves = NT / warpSize;
  if (lane == 0)
    s_part[wave] = sumsq;
  __syncthreads();
  if (wave == 0) {
    float v = lane < waves ? s_part[lane] : 0.f;
    for (int off = warpSize / 2; off > 0; off >>= 1)
      v += __shfl_xor(v, off);
    if (lane == 0)
      s_inv_rms = rsqrtf(v / static_cast<float>(hidden) + epsilon);
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;
#pragma unroll
  for (int j = 0; j < IT; ++j) {
    const int64_t h = threadIdx.x + int64_t(NT) * j;
    if (h < hidden) {
      const float v = y[j] * inv_rms * sc[j];
      hc_store(normed_row + h, v);
      if constexpr (QUANT)
        hc_quant32(hc_round<T>(v), branch_row * hidden + h, a_quant, a_scale);
    }
  }
}

// Extra blocks that read a prefetch of `bytes` in all: about ten thousand
// threads, each a few strided 16-byte loads, read 1 MB inside a ~6 us kernel
// without lengthening it (decode GEMV micro-benchmark).
constexpr int64_t kPrefetchThreads = 10240;
inline int64_t prefetch_blocks(int64_t bytes, int threads) {
  return bytes > 0 ? (kPrefetchThreads + threads - 1) / threads : 0;
}

// Launches the wide kernel when the call has few enough (row, branch) pairs
// and hidden fits 4 elements per thread; false leaves it to the 256-thread
// kernel. QUANT needs hidden % 32 == 0 so 32 aligned lanes own one group.
// pf_w / pf_s (bytes, 16-byte aligned) add blocks that read them; see
// hip_hyper_connection_post_mix_norm_quant_prefetch.
template <typename T, bool QUANT>
bool launch_post_norm_wide(hipStream_t stream, const void *streams,
                           const void *block_output, const void *gate,
                           const void *stream_mix, const void *scale,
                           void *residual, void *normed, int64_t rows,
                           int64_t branches, int64_t hidden, int feature_gate,
                           int gate_activation, float epsilon,
                           void *a_quant = nullptr, void *a_scale = nullptr,
                           const void *pf_w = nullptr, int64_t pf_w_bytes = 0,
                           const void *pf_s = nullptr, int64_t pf_s_bytes = 0) {
  const int64_t blocks = rows * branches;
  if (blocks <= 0 || blocks > kPostNormWideMaxBlocks)
    return false;
  const int64_t pf_blocks =
      pf_w ? prefetch_blocks(pf_w_bytes, kPostNormWideThreads) : 0;
  auto go = [&](auto kernel) {
    hipLaunchKernelGGL(kernel, dim3(static_cast<unsigned>(blocks + pf_blocks)),
                       dim3(kPostNormWideThreads), 0, stream,
                       static_cast<const T *>(streams),
                       static_cast<const T *>(block_output),
                       static_cast<const T *>(gate),
                       static_cast<const T *>(stream_mix),
                       static_cast<const T *>(scale), static_cast<T *>(residual),
                       static_cast<T *>(normed), rows, branches, hidden,
                       feature_gate, gate_activation, epsilon,
                       static_cast<int8_t *>(a_quant),
                       static_cast<float *>(a_scale),
                       static_cast<const uint4 *>(pf_w),
                       pf_blocks ? pf_w_bytes / 16 : 0,
                       static_cast<const uint4 *>(pf_s),
                       pf_blocks && pf_s ? pf_s_bytes / 16 : 0);
    return true;
  };
  constexpr int64_t NT = kPostNormWideThreads;
  if (hidden <= NT)
    return go(hip_hc_post_mix_norm_wide_kernel<T, 1, QUANT>);
  if (hidden <= 2 * NT)
    return go(hip_hc_post_mix_norm_wide_kernel<T, 2, QUANT>);
  if (hidden <= 3 * NT)
    return go(hip_hc_post_mix_norm_wide_kernel<T, 3, QUANT>);
  if (hidden <= 4 * NT)
    return go(hip_hc_post_mix_norm_wide_kernel<T, 4, QUANT>);
  return false;
}

template <typename T>
int launch_post_norm(hipStream_t stream, const void *streams,
                     const void *block_output, const void *gate,
                     const void *stream_mix, const void *scale, void *residual,
                     void *normed, int64_t rows, int64_t branches,
                     int64_t hidden, int feature_gate, int gate_activation,
                     float epsilon) {
  int64_t blocks = rows * branches;
  if (blocks <= 0)
    return 0;
  if (blocks > 0x7fffffff)
    return -1;
  if (launch_post_norm_wide<T, false>(stream, streams, block_output, gate,
                                      stream_mix, scale, residual, normed, rows,
                                      branches, hidden, feature_gate,
                                      gate_activation, epsilon))
    return 0;
  hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_hc_post_mix_norm_kernel<T>),
                     dim3(static_cast<unsigned>(blocks)), dim3(256), 0, stream,
                     static_cast<const T *>(streams),
                     static_cast<const T *>(block_output),
                     static_cast<const T *>(gate),
                     static_cast<const T *>(stream_mix),
                     static_cast<const T *>(scale), static_cast<T *>(residual),
                     static_cast<T *>(normed), rows, branches, hidden,
                     feature_gate, gate_activation, epsilon);
  return 0;
}

// One-row pre-mix whose gate is computed in place: gate = W4A8 GEMV of
// swish(x) quantized per 32, as the decode path runs hip.swish (scaledSwish),
// matmul_nbits_quant_act_i8_g32_kernel and matmul_nbits_gemv_dp4a_kernel, and
// each step here repeats theirs so the result is bit-identical:
//   - the swish rounds z, alpha * z, the sigmoid and the product to fp16;
//   - the group maximum and the quantized sum are exact under any order;
//   - a GEMV column's group partials meet in the order of that kernel's
//     32-lane shuffle tree (lane g holds group g, lanes past the last group
//     add zero): lane l of the 4 here folds (l + l+8) + (l+4 + l+12), and
//     the 2-1 shuffles finish the tree;
//   - the column is rounded to fp16 as the GEMV stores it before the
//     pre-mix kernel's sigmoid and branch sum.
// A workgroup owns 32 hidden positions (one quantization group of the
// output) for all kHcGateBranches branches.
constexpr int kHcGateBranches = 4;
constexpr int kHcGateTile = 32;
constexpr int kHcGateLanes = 4;
constexpr int kHcGateThreads = kHcGateBranches * kHcGateTile * kHcGateLanes;
constexpr int kHcGateMaxK = 512;
constexpr int kHcGateMaxGroups = kHcGateMaxK / 32;
constexpr int kHcGatePerLane = kHcGateMaxGroups / kHcGateLanes;

__device__ inline __half hc_scaled_swish(float x, float alpha,
                                         float input_scale) {
  const float s = hc_round<__half>(input_scale);
  const float z = hc_round<__half>(s * x);
  const float typed_alpha = hc_round<__half>(alpha);
  const float scaled = hc_round<__half>(typed_alpha * z);
  float sig = 1.0f / (1.0f + expf(-scaled));
  sig = hc_round<__half>(sig);
  return __float2half(z * sig);
}

template <bool QUANT>
__global__ __launch_bounds__(kHcGateThreads) void hip_hc_gate_pre_mix_kernel(
    const __half *__restrict__ x, const uint8_t *__restrict__ B,
    const __half *__restrict__ scales, const __half *__restrict__ streams,
    __half *__restrict__ output, int8_t *__restrict__ a_quant,
    float *__restrict__ a_scale, int hidden, int K, float alpha,
    float input_scale, float reduction_scale) {
  // Activations in the quantizer's deinterleaved layout, read as words.
  __shared__ int s_q[kHcGateMaxK / 4];
  __shared__ float s_sc[kHcGateMaxGroups];
  __shared__ int s_sum[kHcGateMaxGroups];
  __shared__ __half s_gate[kHcGateBranches * kHcGateTile];
  const int tid = threadIdx.x;
  const int groups = K / 32;
  const int h0 = blockIdx.x * kHcGateTile;

  // Loads in the order they are consumed: vmcnt retires in issue order, so
  // waiting for x and the streams does not wait for the weights, whose
  // latency then overlaps the swish. A lane's missing groups re-read group 0
  // unconditionally rather than behind a branch.
  const __half xin = x[tid < K ? tid : 0];
  __half st[kHcGateBranches];
  if (tid < kHcGateTile) {
#pragma unroll
    for (int c = 0; c < kHcGateBranches; ++c)
      st[c] = streams[static_cast<int64_t>(c) * hidden + h0 + tid];
  }
  const int col = tid / kHcGateLanes;
  const int lane = tid % kHcGateLanes;
  const int64_t n = static_cast<int64_t>(col / kHcGateTile) * hidden + h0 +
                    col % kHcGateTile;
  const uint8_t *brow = B + n * (K / 2);
  const __half *srow = scales + n * groups;
  uint4 w[kHcGatePerLane];
  __half sh[kHcGatePerLane];
#pragma unroll
  for (int i = 0; i < kHcGatePerLane; i++) {
    const int g = lane + kHcGateLanes * i < groups ? lane + kHcGateLanes * i : 0;
    w[i] = *reinterpret_cast<const uint4 *>(brow + g * 16);
    sh[i] = srow[g];
  }

  if (tid < K) {
    const float v =
        __half2float(hc_scaled_swish(__half2float(xin), alpha, input_scale));
    float gmax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      gmax = fmaxf(gmax, __shfl_xor(gmax, off));
    const float inv_scale = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    int q = __float2int_rn(v * inv_scale);
    q = max(-127, min(127, q));
    int sum = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      sum += __shfl_xor(sum, off);
    const int g = tid >> 5, e = tid & 31, p = e & 7;
    reinterpret_cast<int8_t *>(
        s_q)[g * 32 + (e >> 3) * 8 + ((p & 1) ? 4 : 0) + (p >> 1)] =
        static_cast<int8_t>(q);
    if (e == 0) {
      s_sc[g] = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 1.0f;
      s_sum[g] = sum;
    }
  }
  __syncthreads();

  auto partial = [&](int i) -> float {
    const int g = lane + kHcGateLanes * i;
    if (g >= groups)
      return 0.0f;
    const unsigned comp[4] = {w[i].x, w[i].y, w[i].z, w[i].w};
    int dot = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int lo_w = static_cast<int>(comp[j] & 0x0F0F0F0Fu);
      const int hi_w = static_cast<int>((comp[j] >> 4) & 0x0F0F0F0Fu);
      dot = hipdnn_sudot4(s_q[g * 8 + j * 2], lo_w, dot);
      dot = hipdnn_sudot4(s_q[g * 8 + j * 2 + 1], hi_w, dot);
    }
    float acc = 0.0f;
    acc += s_sc[g] * static_cast<float>(sh[i]) *
           static_cast<float>(dot - s_sum[g] * 8);
    return acc;
  };
  float v = (partial(0) + partial(2)) + (partial(1) + partial(3));
  v += __shfl_down(v, 2, kHcGateLanes);
  v += __shfl_down(v, 1, kHcGateLanes);
  if (lane == 0)
    s_gate[col] = static_cast<__half>(v);
  __syncthreads();

  if (tid < kHcGateTile) {
    const int64_t h = h0 + tid;
    float sum = 0.f;
    for (int c = 0; c < kHcGateBranches; ++c) {
      float g = hc_sigmoid<__half>(
          __half2float(s_gate[c * kHcGateTile + tid]));
      sum += __half2float(st[c]) * g;
    }
    hc_store(output + h, sum * reduction_scale);
    if constexpr (QUANT)
      hc_quant32(hc_round<__half>(sum * reduction_scale), h, a_quant, a_scale);
  }
}

// The same pre-mix with its gate computed in place for 2..kHcGateMaxRows rows,
// bit-identical to the sequence those rows run: hip.swish (scaledSwish),
// matmul_nbits_quant_act_i8_g32_kernel, the column-per-thread
// matmul_nbits_gemv_dp4a_smallk_kernel (each row adds its 32-wide groups in
// order, one thread per column and row) and hip_hc_pre_mix_kernel<__half,
// false> (above one row the pre-mix has no quantized copy). A workgroup owns
// 32 hidden positions of every row for all branches; kHcGateRowLanes threads
// per column take rows l, l + kHcGateRowLanes. G > 0 fixes K / 32.
constexpr int kHcGateMaxRows = 8;
constexpr int kHcGateRowLanes = 4;
constexpr int kHcGateCols = kHcGateBranches * kHcGateTile;
constexpr int kHcGateRowsThreads = kHcGateCols * kHcGateRowLanes;

template <int G>
__global__ __launch_bounds__(kHcGateRowsThreads) void hip_hc_gate_pre_mix_rows_kernel(
    const __half *__restrict__ x, const uint8_t *__restrict__ B,
    const __half *__restrict__ scales, const __half *__restrict__ streams,
    __half *__restrict__ output, int rows, int hidden, int K, float alpha,
    float input_scale, float reduction_scale) {
  constexpr int kG = G > 0 ? G : kHcGateMaxGroups;
  constexpr int kWaves = kHcGateRowsThreads / 32;
  constexpr int kTasks = (kHcGateMaxRows * kG + kWaves - 1) / kWaves;
  constexpr int kRowsPerLane = kHcGateMaxRows / kHcGateRowLanes;
  __shared__ int s_q[kHcGateMaxRows * kHcGateMaxK / 4];
  __shared__ float s_sc[kHcGateMaxRows * kHcGateMaxGroups];
  __shared__ int s_sum[kHcGateMaxRows * kHcGateMaxGroups];
  __shared__ __half s_gate[kHcGateMaxRows * kHcGateCols];
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int wave = tid >> 5;
  const int groups = G > 0 ? G : K / 32;
  const int h0 = blockIdx.x * kHcGateTile;

  // Loads in the order they are consumed: the swish inputs of this wave's
  // (row, group) tasks, then the weights, whose latency overlaps the swish.
  __half xin[kTasks];
#pragma unroll
  for (int t = 0; t < kTasks; t++) {
    const int gi = wave + t * kWaves;
    const bool ok = gi < rows * groups;
    const int r = ok ? gi / groups : 0;
    const int g = ok ? gi - r * groups : 0;
    xin[t] = x[static_cast<int64_t>(r) * K + g * 32 + lane];
  }
  // A column's row lanes are adjacent, so their identical loads coalesce. With
  // a run-time group count, missing groups re-read group 0 rather than branch.
  const int col = tid / kHcGateRowLanes;
  const int rl = tid % kHcGateRowLanes;
  const int64_t n = static_cast<int64_t>(col / kHcGateTile) * hidden + h0 +
                    col % kHcGateTile;
  const uint8_t *brow = B + n * (K / 2);
  const __half *srow = scales + n * groups;
  uint4 w[kG];
  float sh[kG];
#pragma unroll
  for (int g = 0; g < kG; g++) {
    const int gg = (G > 0 || g < groups) ? g : 0;
    w[g] = *reinterpret_cast<const uint4 *>(brow + gg * 16);
  }
  if constexpr (G > 0 && G % 2 == 0) {
    // An even group count keeps every scale row 4-byte aligned.
#pragma unroll
    for (int g = 0; g < G; g += 2) {
      const __half2 s2 = *reinterpret_cast<const __half2 *>(srow + g);
      sh[g] = __low2float(s2);
      sh[g + 1] = __high2float(s2);
    }
  } else {
#pragma unroll
    for (int g = 0; g < kG; g++)
      sh[g] = __half2float(srow[(G > 0 || g < groups) ? g : 0]);
  }

#pragma unroll
  for (int t = 0; t < kTasks; t++) {
    const int gi = wave + t * kWaves;
    if (gi >= rows * groups)
      continue;
    const int r = gi / groups;
    const int g = gi - r * groups;
    const float v = __half2float(
        hc_scaled_swish(__half2float(xin[t]), alpha, input_scale));
    float gmax = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      gmax = fmaxf(gmax, __shfl_xor(gmax, off));
    const float inv_scale = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    int q = __float2int_rn(v * inv_scale);
    q = max(-127, min(127, q));
    int sum = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      sum += __shfl_xor(sum, off);
    const int p = lane & 7;
    reinterpret_cast<int8_t *>(s_q)[r * K + g * 32 + (lane >> 3) * 8 +
                                    ((p & 1) ? 4 : 0) + (p >> 1)] =
        static_cast<int8_t>(q);
    if (lane == 0) {
      s_sc[r * groups + g] = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 1.0f;
      s_sum[r * groups + g] = sum;
    }
  }
  __syncthreads();

  // Fully unrolled with a predicate rather than a break: a data-dependent exit
  // would index w[] at run time and put it in scratch.
  float acc[kRowsPerLane];
#pragma unroll
  for (int i = 0; i < kRowsPerLane; i++)
    acc[i] = 0.0f;
#pragma unroll
  for (int g = 0; g < kG; g++) {
    if (g >= groups)
      continue;
    const unsigned comp[4] = {w[g].x, w[g].y, w[g].z, w[g].w};
    int lo_w[4], hi_w[4];
#pragma unroll
    for (int j = 0; j < 4; j++) {
      lo_w[j] = static_cast<int>(comp[j] & 0x0F0F0F0Fu);
      hi_w[j] = static_cast<int>((comp[j] >> 4) & 0x0F0F0F0Fu);
    }
#pragma unroll
    for (int i = 0; i < kRowsPerLane; i++) {
      const int r = rl + i * kHcGateRowLanes;
      if (r >= rows)
        continue;
      const int *a = s_q + (r * groups + g) * 8;
      int dot = 0;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        dot = hipdnn_sudot4(a[2 * j], lo_w[j], dot);
        dot = hipdnn_sudot4(a[2 * j + 1], hi_w[j], dot);
      }
      acc[i] += s_sc[r * groups + g] * sh[g] *
                static_cast<float>(dot - s_sum[r * groups + g] * 8);
    }
  }
#pragma unroll
  for (int i = 0; i < kRowsPerLane; i++) {
    const int r = rl + i * kHcGateRowLanes;
    if (r < rows)
      s_gate[r * kHcGateCols + col] = static_cast<__half>(acc[i]);
  }
  __syncthreads();

  for (int i = tid; i < rows * kHcGateTile; i += kHcGateRowsThreads) {
    const int r = i / kHcGateTile;
    const int hh = i - r * kHcGateTile;
    const int64_t h = h0 + hh;
    float sum = 0.f;
    for (int c = 0; c < kHcGateBranches; ++c) {
      const float g = hc_sigmoid<__half>(
          __half2float(s_gate[r * kHcGateCols + c * kHcGateTile + hh]));
      sum += __half2float(
                 streams[(static_cast<int64_t>(r) * kHcGateBranches + c) *
                             hidden +
                         h]) *
             g;
    }
    hc_store(output + static_cast<int64_t>(r) * hidden + h,
             sum * reduction_scale);
  }
}

} // namespace

extern "C" int hip_hyper_connection_pre_mix(
    void *stream, const void *streams, const void *pre_mix, void *output,
    int64_t rows, int64_t branches, int64_t hidden, int feature_gate,
    int gate_sigmoid, float reduction_scale, int hip_dtype) {
  if (!streams || !pre_mix || !output || branches <= 0 || hidden <= 0 ||
      rows < 0)
    return -1;
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  int rc = 0;
  if (hip_dtype == HIP_DTYPE_FLOAT16) {
    rc = launch_pre<__half>(hip_stream, streams, pre_mix, output, rows, branches,
                            hidden, feature_gate, gate_sigmoid, reduction_scale);
  } else if (hip_dtype == HIP_DTYPE_FLOAT32) {
    rc = launch_pre<float>(hip_stream, streams, pre_mix, output, rows, branches,
                           hidden, feature_gate, gate_sigmoid, reduction_scale);
  } else {
    fprintf(stderr,
            "[custom_kernels] hip_hyper_connection_pre_mix: unsupported "
            "dtype=%d\n",
            hip_dtype);
    return -1;
  }
  if (rc != 0)
    return rc;
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_hyper_connection_pre_mix launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

extern "C" int hip_hyper_connection_post_mix(
    void *stream, const void *streams, const void *block_output,
    const void *post_mix, const void *stream_mix, void *output, int64_t rows,
    int64_t branches, int64_t hidden, int feature_gate, int hip_dtype) {
  if (!streams || !block_output || !post_mix || !output || branches <= 0 ||
      hidden <= 0 || rows < 0)
    return -1;
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  int rc = 0;
  if (hip_dtype == HIP_DTYPE_FLOAT16) {
    rc = launch_post<__half>(hip_stream, streams, block_output, post_mix,
                             stream_mix, output, rows, branches, hidden,
                             feature_gate);
  } else if (hip_dtype == HIP_DTYPE_FLOAT32) {
    rc = launch_post<float>(hip_stream, streams, block_output, post_mix,
                            stream_mix, output, rows, branches, hidden,
                            feature_gate);
  } else {
    fprintf(stderr,
            "[custom_kernels] hip_hyper_connection_post_mix: unsupported "
            "dtype=%d\n",
            hip_dtype);
    return -1;
  }
  if (rc != 0)
    return rc;
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_hyper_connection_post_mix launch failed: "
            "%s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

extern "C" int hip_hyper_connection_post_mix_norm(
    void *stream, const void *streams, const void *block_output,
    const void *gate, const void *stream_mix, const void *scale,
    void *residual, void *normed, int64_t rows, int64_t branches,
    int64_t hidden, int feature_gate, int gate_activation, float epsilon,
    int hip_dtype) {
  if (!streams || !block_output || !gate || !scale || !residual || !normed ||
      branches <= 0 || hidden <= 0 || rows < 0)
    return -1;
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  int rc = 0;
  if (hip_dtype == HIP_DTYPE_FLOAT16) {
    rc = launch_post_norm<__half>(hip_stream, streams, block_output, gate,
                                  stream_mix, scale, residual, normed, rows,
                                  branches, hidden, feature_gate,
                                  gate_activation, epsilon);
  } else if (hip_dtype == HIP_DTYPE_FLOAT32) {
    rc = launch_post_norm<float>(hip_stream, streams, block_output, gate,
                                 stream_mix, scale, residual, normed, rows,
                                 branches, hidden, feature_gate, gate_activation,
                                 epsilon);
  } else {
    fprintf(stderr,
            "[custom_kernels] hip_hyper_connection_post_mix_norm: unsupported "
            "dtype=%d\n",
            hip_dtype);
    return -1;
  }
  if (rc != 0)
    return rc;
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_hyper_connection_post_mix_norm launch "
            "failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

extern "C" int hip_hyper_connection_pre_mix_quant(
    void *stream, const void *streams, const void *pre_mix, void *output,
    int64_t rows, int64_t branches, int64_t hidden, int feature_gate,
    int gate_sigmoid, float reduction_scale, void *a_quant, void *a_scale) {
  if (!streams || !pre_mix || !output || !a_quant || !a_scale ||
      branches <= 0 || !hip_norm_quant_supported(rows, hidden, 32))
    return static_cast<int>(hipErrorInvalidValue);
  dim3 grid;
  int threads = launch_count(rows * hidden, grid);
  if (threads <= 0)
    return -1;
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_hc_pre_mix_kernel<__half, true>), grid,
                     dim3(threads), 0, hip_stream,
                     static_cast<const __half *>(streams),
                     static_cast<const __half *>(pre_mix),
                     static_cast<__half *>(output), rows, branches, hidden,
                     feature_gate, gate_sigmoid, reduction_scale,
                     static_cast<int8_t *>(a_quant),
                     static_cast<float *>(a_scale));
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_hyper_connection_pre_mix_quant launch "
            "failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

extern "C" int hip_hyper_connection_post_mix_norm_quant(
    void *stream, const void *streams, const void *block_output,
    const void *gate, const void *stream_mix, const void *scale,
    void *residual, void *normed, int64_t rows, int64_t branches,
    int64_t hidden, int feature_gate, int gate_activation, float epsilon,
    void *a_quant, void *a_scale) {
  return hip_hyper_connection_post_mix_norm_quant_prefetch(
      stream, streams, block_output, gate, stream_mix, scale, residual, normed,
      rows, branches, hidden, feature_gate, gate_activation, epsilon, a_quant,
      a_scale, nullptr, 0, nullptr, 0);
}

extern "C" int hip_hyper_connection_post_mix_norm_quant_prefetch(
    void *stream, const void *streams, const void *block_output,
    const void *gate, const void *stream_mix, const void *scale,
    void *residual, void *normed, int64_t rows, int64_t branches,
    int64_t hidden, int feature_gate, int gate_activation, float epsilon,
    void *a_quant, void *a_scale, const void *prefetch_w,
    int64_t prefetch_w_bytes, const void *prefetch_s,
    int64_t prefetch_s_bytes) {
  if (!streams || !block_output || !gate || !scale || !residual || !normed ||
      !a_quant || !a_scale || branches <= 0 || hidden <= 0 ||
      !hip_norm_quant_supported(rows, branches * hidden, 32))
    return static_cast<int>(hipErrorInvalidValue);
  // A branch that does not start on a group boundary takes the plain kernel
  // and the standalone quantizer, which write the same bytes.
  if (hidden % 32 != 0) {
    int rc = hip_hyper_connection_post_mix_norm(
        stream, streams, block_output, gate, stream_mix, scale, residual,
        normed, rows, branches, hidden, feature_gate, gate_activation, epsilon,
        HIP_DTYPE_FLOAT16);
    if (rc != 0)
      return rc;
    return hip_matmul_nbits_quant_act_i8(stream, normed, rows,
                                         branches * hidden, 32, a_quant,
                                         a_scale);
  }
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  if (!launch_post_norm_wide<__half, true>(
          hip_stream, streams, block_output, gate, stream_mix, scale, residual,
          normed, rows, branches, hidden, feature_gate, gate_activation,
          epsilon, a_quant, a_scale, prefetch_w, prefetch_w_bytes, prefetch_s,
          prefetch_s_bytes))
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(hip_hc_post_mix_norm_kernel<__half, true>),
        dim3(static_cast<unsigned>(rows * branches)), dim3(256), 0, hip_stream,
        static_cast<const __half *>(streams),
        static_cast<const __half *>(block_output),
        static_cast<const __half *>(gate),
        static_cast<const __half *>(stream_mix),
        static_cast<const __half *>(scale), static_cast<__half *>(residual),
        static_cast<__half *>(normed), rows, branches, hidden, feature_gate,
        gate_activation, epsilon, static_cast<int8_t *>(a_quant),
        static_cast<float *>(a_scale));
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_hyper_connection_post_mix_norm_quant launch "
            "failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

extern "C" int hip_hyper_connection_gate_pre_mix_supported(int64_t branches,
                                                           int64_t hidden,
                                                           int64_t K) {
  return !hipdnn_device_is_wave64() && branches == kHcGateBranches &&
         hidden > 0 && hidden % kHcGateTile == 0 && K > 0 && K % 32 == 0 &&
         K <= kHcGateMaxK;
}

extern "C" int hip_hyper_connection_gate_pre_mix(
    void *stream, const void *x, const void *B, const void *scales,
    const void *streams, void *output, int64_t branches, int64_t hidden,
    int64_t K, double swish_alpha, double swish_input_scale,
    float reduction_scale, void *a_quant, void *a_scale) {
  if (!x || !B || !scales || !streams || !output || (!a_quant != !a_scale) ||
      !hip_hyper_connection_gate_pre_mix_supported(branches, hidden, K))
    return static_cast<int>(hipErrorInvalidValue);
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  const dim3 grid(static_cast<unsigned>(hidden / kHcGateTile));
  const float alpha = static_cast<float>(swish_alpha);
  const float input_scale = static_cast<float>(swish_input_scale);
  if (a_quant)
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(hip_hc_gate_pre_mix_kernel<true>), grid,
        dim3(kHcGateThreads), 0, hip_stream, static_cast<const __half *>(x),
        static_cast<const uint8_t *>(B), static_cast<const __half *>(scales),
        static_cast<const __half *>(streams), static_cast<__half *>(output),
        static_cast<int8_t *>(a_quant), static_cast<float *>(a_scale),
        static_cast<int>(hidden), static_cast<int>(K), alpha, input_scale,
        reduction_scale);
  else
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(hip_hc_gate_pre_mix_kernel<false>), grid,
        dim3(kHcGateThreads), 0, hip_stream, static_cast<const __half *>(x),
        static_cast<const uint8_t *>(B), static_cast<const __half *>(scales),
        static_cast<const __half *>(streams), static_cast<__half *>(output),
        nullptr, nullptr, static_cast<int>(hidden), static_cast<int>(K), alpha,
        input_scale, reduction_scale);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_hyper_connection_gate_pre_mix launch "
            "failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

extern "C" int hip_hyper_connection_gate_pre_mix_rows(
    void *stream, const void *x, const void *B, const void *scales,
    const void *streams, void *output, int64_t rows, int64_t branches,
    int64_t hidden, int64_t K, double swish_alpha, double swish_input_scale,
    float reduction_scale) {
  if (!x || !B || !scales || !streams || !output || rows < 2 ||
      rows > kHcGateMaxRows ||
      !hip_hyper_connection_gate_pre_mix_supported(branches, hidden, K))
    return static_cast<int>(hipErrorInvalidValue);
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  const dim3 grid(static_cast<unsigned>(hidden / kHcGateTile));
  auto launch = [&](auto kernel) {
    hipLaunchKernelGGL(kernel, grid, dim3(kHcGateRowsThreads), 0, hip_stream,
                       static_cast<const __half *>(x),
                       static_cast<const uint8_t *>(B),
                       static_cast<const __half *>(scales),
                       static_cast<const __half *>(streams),
                       static_cast<__half *>(output), static_cast<int>(rows),
                       static_cast<int>(hidden), static_cast<int>(K),
                       static_cast<float>(swish_alpha),
                       static_cast<float>(swish_input_scale), reduction_scale);
  };
  if (K == 320)
    launch(hip_hc_gate_pre_mix_rows_kernel<10>);
  else
    launch(hip_hc_gate_pre_mix_rows_kernel<0>);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_hyper_connection_gate_pre_mix_rows launch "
            "failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}
