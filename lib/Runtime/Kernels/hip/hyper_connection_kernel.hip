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

template <typename T>
__global__ void hip_hc_pre_mix_kernel(const T *__restrict__ streams,
                                      const T *__restrict__ gate,
                                      T *__restrict__ output, int64_t rows,
                                      int64_t branches, int64_t hidden,
                                      int feature_gate, int gate_sigmoid,
                                      float reduction_scale) {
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

// One block per (row, branch).
template <typename T>
__global__ void hip_hc_post_mix_norm_kernel(
    const T *__restrict__ streams, const T *__restrict__ block_output,
    const T *__restrict__ gate, const T *__restrict__ stream_mix,
    const T *__restrict__ scale, T *__restrict__ residual, T *__restrict__ normed,
    int64_t rows, int64_t branches, int64_t hidden, int feature_gate,
    int gate_activation, float epsilon) {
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
    hc_store(normed_row + h, y * inv_rms * hc_load(scale_row + h));
  }
}

// hip_hc_post_mix_norm_kernel for the no-stream-mix, per-branch-gate form
// (Qwen3.8-Flash-Next) over 16-byte chunks of hidden: thread t of a block owns
// chunks t, t + threads, ... and keeps its y values in registers, so the norm does
// not re-read the residual it just wrote. y, the sum of squares and normed
// are computed as in the scalar kernel (y rounded to T before it is squared).
// Up to kHcPostVecMaxChunks * kHcPostVecThreads chunks per row. 2007 x 4 x
// 2560 fp16: 0.61 ms at 256 threads, 0.63 at 128, 0.65 at 64 (scalar kernel
// 0.77).
constexpr int kHcPostVecThreads = 256;
constexpr int kHcPostVecMaxChunks = 4;

template <typename T>
__global__ void __launch_bounds__(kHcPostVecThreads)
hip_hc_post_mix_norm_vec_kernel(const T *__restrict__ streams,
                                const T *__restrict__ block_output,
                                const T *__restrict__ gate,
                                const T *__restrict__ scale,
                                T *__restrict__ residual, T *__restrict__ normed,
                                int64_t rows, int64_t branches, int64_t hidden,
                                int gate_activation, float epsilon) {
  constexpr int kN = HcVec<T>::kN;
  const int64_t branch_row = static_cast<int64_t>(blockIdx.x);
  const int64_t row = branch_row / branches;
  const int64_t c = branch_row - row * branches;
  const int chunks = static_cast<int>(hidden / kN);
  const float g =
      hc_gate<T>(hc_load(gate + row * branches + c), gate_activation);
  const T *stream_row = streams + branch_row * hidden;
  const T *block_row = block_output + row * hidden;

  float y[kHcPostVecMaxChunks][kN];
  float sumsq = 0.f;
#pragma unroll
  for (int j = 0; j < kHcPostVecMaxChunks; ++j) {
    const int ch = threadIdx.x + j * kHcPostVecThreads;
    if (ch >= chunks)
      break;
    const HcVec<T> s = *reinterpret_cast<const HcVec<T> *>(stream_row + ch * kN);
    const HcVec<T> b = *reinterpret_cast<const HcVec<T> *>(block_row + ch * kN);
    HcVec<T> out;
#pragma unroll
    for (int k = 0; k < kN; ++k) {
      y[j][k] = hc_round<T>(hc_load(&s.v[k]) + g * hc_load(&b.v[k]));
      hc_store(&out.v[k], y[j][k]);
      sumsq += y[j][k] * y[j][k];
    }
    *reinterpret_cast<HcVec<T> *>(residual + branch_row * hidden + ch * kN) = out;
  }

  // Block sum: wave partials through LDS.
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    sumsq += __shfl_xor(sumsq, off);
  __shared__ float s_wave[kHcPostVecThreads / 32];
  if ((threadIdx.x & 31) == 0)
    s_wave[threadIdx.x >> 5] = sumsq;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < kHcPostVecThreads / 32; ++w)
    total += s_wave[w];
  const float inv_rms = rsqrtf(total / static_cast<float>(hidden) + epsilon);

  const T *scale_row = scale + c * hidden;
#pragma unroll
  for (int j = 0; j < kHcPostVecMaxChunks; ++j) {
    const int ch = threadIdx.x + j * kHcPostVecThreads;
    if (ch >= chunks)
      break;
    const HcVec<T> sc = *reinterpret_cast<const HcVec<T> *>(scale_row + ch * kN);
    HcVec<T> out;
#pragma unroll
    for (int k = 0; k < kN; ++k)
      hc_store(&out.v[k], y[j][k] * inv_rms * hc_load(&sc.v[k]));
    *reinterpret_cast<HcVec<T> *>(normed + branch_row * hidden + ch * kN) = out;
  }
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
  constexpr int kN = HcVec<T>::kN;
  if (!stream_mix && !feature_gate && hidden % kN == 0 &&
      hidden / kN <= kHcPostVecMaxChunks * kHcPostVecThreads &&
      hc_aligned16(streams) && hc_aligned16(block_output) &&
      hc_aligned16(scale) && hc_aligned16(residual) && hc_aligned16(normed)) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_hc_post_mix_norm_vec_kernel<T>),
                       dim3(static_cast<unsigned>(blocks)),
                       dim3(kHcPostVecThreads), 0, stream,
                       static_cast<const T *>(streams),
                       static_cast<const T *>(block_output),
                       static_cast<const T *>(gate),
                       static_cast<const T *>(scale), static_cast<T *>(residual),
                       static_cast<T *>(normed), rows, branches, hidden,
                       gate_activation, epsilon);
    return 0;
  }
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

// ---------------------------------------------------------------------------
// Dynamic mix weights of one hyper-connection (Qwen3.8-Flash-Next):
//   d     = x W_down^T                         [mix + branches], int4
//   s     = ScaledSiLU(d[:mix], silu_scale)    [mix]
//   gate  = d[mix:]                            [branches]
//   u     = s W_up^T                           [branches * hidden], int4
//   mixed = reduction_scale * sum_c x[c, h] * round(sigmoid(u[c, h]))
// Weights are symmetric int4 (zero point 8) in 32-wide blocks with fp16
// scales, rows of K/2 bytes. Each elementwise step rounds to fp16 as the
// separate Mul / Swish / HyperConnectionPreMix nodes do. The GEMVs use fp16
// activations through v_dot2_f32_f16.
// ---------------------------------------------------------------------------
typedef _Float16 hcdm_h2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ hcdm_h2 hcdm_as_h2(uint32_t u) {
  return __builtin_bit_cast(hcdm_h2, u);
}

// x staged in LDS as, per 8 elements, (x0,x4) (x1,x5) (x2,x6) (x3,x7): the
// pairs the nibble masks below take from one packed uint32 of weights.
__device__ __forceinline__ void hcdm_stage(const __half *x, uint32_t *xs, int K,
                                           int tid, int nthreads) {
  for (int g = tid; g < K / 8; g += nthreads) {
    const uint4 v = *reinterpret_cast<const uint4 *>(x + g * 8);
    uint4 p;
    p.x = __builtin_amdgcn_perm(v.z, v.x, 0x05040100);
    p.y = __builtin_amdgcn_perm(v.z, v.x, 0x07060302);
    p.z = __builtin_amdgcn_perm(v.w, v.y, 0x05040100);
    p.w = __builtin_amdgcn_perm(v.w, v.y, 0x07060302);
    *reinterpret_cast<uint4 *>(xs + g * 4) = p;
  }
}

// sum over one 32-element block of (w - 8) * x, fp32 accumulate.
__device__ __forceinline__ float hcdm_block_dot(uint4 w, const uint32_t *xs) {
  const hcdm_h2 zoff = {static_cast<_Float16>(1032.0f),
                        static_cast<_Float16>(1032.0f)};
  const uint32_t ws[4] = {w.x, w.y, w.z, w.w};
  float acc = 0.f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint4 xp = *reinterpret_cast<const uint4 *>(xs + i * 4);
    const uint32_t u = ws[i];
    acc = __builtin_amdgcn_fdot2(
        hcdm_as_h2((u & 0x000F000Fu) | 0x64006400u) - zoff, hcdm_as_h2(xp.x),
        acc, false);
    acc = __builtin_amdgcn_fdot2(
        hcdm_as_h2(((u >> 4) & 0x000F000Fu) | 0x64006400u) - zoff,
        hcdm_as_h2(xp.y), acc, false);
    acc = __builtin_amdgcn_fdot2(
        hcdm_as_h2(((u >> 8) & 0x000F000Fu) | 0x64006400u) - zoff,
        hcdm_as_h2(xp.z), acc, false);
    acc = __builtin_amdgcn_fdot2(
        hcdm_as_h2(((u >> 12) & 0x000F000Fu) | 0x64006400u) - zoff,
        hcdm_as_h2(xp.w), acc, false);
  }
  return acc;
}

// round(z * round(sigmoid(z))), z = round(round(v) * silu_scale): Mul + Swish.
__device__ __forceinline__ float hcdm_scaled_silu(float v, float silu_scale) {
  const float z = hc_round<__half>(hc_round<__half>(v) * silu_scale);
  return hc_round<__half>(z * hc_sigmoid<__half>(z));
}

// Down projection: kHcdmDownRows rows per block, two waves per row splitting
// the K blocks, all of a lane's weight blocks loaded before x is staged so
// the DRAM latency is paid once. Row n < mix writes the ScaledSiLU input of
// the up projection; the rest write the raw branch gate.
constexpr int kHcdmDownRows = 4;
constexpr int kHcdmDownWaves = 2;
constexpr int kHcdmDownMaxBlocks = 5;  // per lane: K <= 32 * 64 * 5
constexpr int kHcdmDownThreads = kHcdmDownRows * kHcdmDownWaves * 32;

__global__ void __launch_bounds__(kHcdmDownThreads)
hcdm_down_kernel(const __half *__restrict__ x, const uint8_t *__restrict__ w,
                 const __half *__restrict__ scales, __half *__restrict__ s,
                 __half *__restrict__ gate, int n_rows, int mix, int K,
                 float silu_scale) {
  extern __shared__ uint32_t xs[];
  __shared__ float part[kHcdmDownRows * kHcdmDownWaves];
  const int wave = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int r = wave / kHcdmDownWaves;
  const int sub = (wave % kHcdmDownWaves) * 32 + lane;
  const int row = blockIdx.x * kHcdmDownRows + r;
  const int kb = K / 32;
  const int rr = row < n_rows ? row : 0;
  uint4 wv[kHcdmDownMaxBlocks];
  float sc[kHcdmDownMaxBlocks];
#pragma unroll
  for (int j = 0; j < kHcdmDownMaxBlocks; ++j) {
    const int b = sub + j * 32 * kHcdmDownWaves;
    if (b < kb) {
      wv[j] = *reinterpret_cast<const uint4 *>(
          w + static_cast<int64_t>(rr) * (K / 2) + b * 16);
      sc[j] = __half2float(scales[static_cast<int64_t>(rr) * kb + b]);
    }
  }
  hcdm_stage(x, xs, K, threadIdx.x, kHcdmDownThreads);
  __syncthreads();
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < kHcdmDownMaxBlocks; ++j) {
    const int b = sub + j * 32 * kHcdmDownWaves;
    if (b < kb)
      acc += sc[j] * hcdm_block_dot(wv[j], xs + b * 16);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_xor(acc, off);
  if (lane == 0)
    part[wave] = acc;
  __syncthreads();
  const int out_row = blockIdx.x * kHcdmDownRows + threadIdx.x;
  if (threadIdx.x < kHcdmDownRows && out_row < n_rows) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < kHcdmDownWaves; ++i)
      v += part[threadIdx.x * kHcdmDownWaves + i];
    if (out_row < mix)
      s[out_row] = __float2half(hcdm_scaled_silu(v, silu_scale));
    else
      gate[out_row - mix] = __float2half(v);
  }
}

// Up projection fused with the sigmoid feature gate and the pre-mix sum. A
// block owns kHcdmUpHidden hidden positions for all branches, so the branch
// sum stays in the block: two lanes per up-projection row, then the
// per-(branch, h) products go through LDS and are summed in branch order.
constexpr int kHcdmUpHidden = 32;
constexpr int kHcdmUpLanes = 2;
constexpr int kHcdmUpMaxBlocks = 5;  // per lane: K <= 32 * 2 * 5
constexpr int kHcdmUpBranches = 4;
constexpr int kHcdmUpThreads = kHcdmUpHidden * kHcdmUpBranches * kHcdmUpLanes;

__global__ void __launch_bounds__(kHcdmUpThreads)
hcdm_up_premix_kernel(const __half *__restrict__ s,
                      const uint8_t *__restrict__ w,
                      const __half *__restrict__ scales,
                      const __half *__restrict__ x, __half *__restrict__ mixed,
                      int hidden, int K, float reduction_scale) {
  __shared__ uint32_t ss[kHcdmUpMaxBlocks * kHcdmUpLanes * 16];
  __shared__ float prod[kHcdmUpBranches][kHcdmUpHidden];
  const int t = threadIdx.x / kHcdmUpLanes;  // (branch, h) pair in the block
  const int sub = threadIdx.x % kHcdmUpLanes;
  const int c = t / kHcdmUpHidden;
  const int hl = t % kHcdmUpHidden;
  const int h = blockIdx.x * kHcdmUpHidden + hl;
  const int hh = h < hidden ? h : 0;
  const int64_t row = static_cast<int64_t>(c) * hidden + hh;
  const int kb = K / 32;
  uint4 wv[kHcdmUpMaxBlocks];
  float sc[kHcdmUpMaxBlocks];
#pragma unroll
  for (int j = 0; j < kHcdmUpMaxBlocks; ++j) {
    const int b = sub + j * kHcdmUpLanes;
    if (b < kb) {
      wv[j] = *reinterpret_cast<const uint4 *>(w + row * (K / 2) + b * 16);
      sc[j] = __half2float(scales[row * kb + b]);
    }
  }
  hcdm_stage(s, ss, K, threadIdx.x, kHcdmUpThreads);
  __syncthreads();
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < kHcdmUpMaxBlocks; ++j) {
    const int b = sub + j * kHcdmUpLanes;
    if (b < kb)
      acc += sc[j] * hcdm_block_dot(wv[j], ss + b * 16);
  }
#pragma unroll
  for (int off = kHcdmUpLanes / 2; off > 0; off >>= 1)
    acc += __shfl_xor(acc, off);
  if (sub == 0)
    prod[c][hl] = __half2float(x[row]) *
                  hc_sigmoid<__half>(hc_round<__half>(acc));
  __syncthreads();
  if (threadIdx.x < kHcdmUpHidden && blockIdx.x * kHcdmUpHidden + threadIdx.x <
                                         hidden) {
    float sum = 0.f;
#pragma unroll
    for (int b = 0; b < kHcdmUpBranches; ++b)
      sum += prod[b][threadIdx.x];
    mixed[blockIdx.x * kHcdmUpHidden + threadIdx.x] =
        __float2half(sum * reduction_scale);
  }
}

// Prefill up projection fused with the sigmoid feature gate and the pre-mix
// sum, so u = s W_up^T is never written: a wave computes 16 rows x 16 hidden
// positions of u for all four branches with WMMA (fp16 A rows of s, B
// columns of W_up dequantized to fp16 in registers, fp32 accumulators) and
// writes the mixed rows directly. W_up is 1.6 MB and s a few MB, so both are
// read from cache; the kernel streams the normed streams once. Each step
// rounds as the separate ops do.
constexpr int kHcdmWmmaWaves = 8;     // row groups per block
constexpr int kHcdmWmmaRowTiles = 4;  // row tiles of 16 per wave
constexpr int kHcdmWmmaMaxK = 320;    // W_up columns staged in LDS
constexpr int kHcdmWmmaKStr = kHcdmWmmaMaxK + 8;

#if HIPDNN_HAS_WMMA
typedef _Float16 hcdm_frag __attribute__((ext_vector_type(HIPDNN_WMMA_FRAG_ELEMS)));
typedef float hcdm_acc __attribute__((ext_vector_type(8)));
#endif

// A block owns 16 hidden positions; its waves split the rows,
// kHcdmWmmaRowTiles * 16 each. The block's W_up rows (four branches x 16
// positions x K) are dequantized into LDS once and read by every wave.
__global__ void __launch_bounds__(kHcdmWmmaWaves * 32)
hcdm_up_premix_wmma_kernel(const __half *__restrict__ s,
                           const uint8_t *__restrict__ w,
                           const __half *__restrict__ scales,
                           const __half *__restrict__ x,
                           __half *__restrict__ mixed, int64_t rows,
                           int hidden, int K, float reduction_scale) {
#if HIPDNN_HAS_WMMA
  constexpr int kFrag = HIPDNN_WMMA_FRAG_ELEMS;
  __shared__ __align__(16) _Float16 wb[kHcdmUpBranches * 16][kHcdmWmmaKStr];
  const int lane = threadIdx.x % 32;
  const int wave = threadIdx.x / 32;
  const int ln = lane % 16;
  const int pr = lane / 16;
  const int k_off = hipdnn_wmma_k_off(pr);
  const int h0 = blockIdx.x * 16;
  const int64_t m0 =
      (static_cast<int64_t>(blockIdx.y) * kHcdmWmmaWaves + wave) * 16 *
      kHcdmWmmaRowTiles;
  const int kb = K / 32;
  // Stage: thread t dequantizes 8 weights (one byte quartet) at a time.
  for (int i = threadIdx.x; i < kHcdmUpBranches * 16 * (K / 8);
       i += kHcdmWmmaWaves * 32) {
    const int r = i / (K / 8);
    const int k8 = (i % (K / 8)) * 8;
    const int c = r / 16;
    const int col = r % 16;
    const int64_t n = static_cast<int64_t>(c) * hidden +
                      (h0 + col < hidden ? h0 + col : 0);
    const _Float16 sc =
        static_cast<_Float16>(__half2float(scales[n * kb + k8 / 32]));
    const uint32_t q = *reinterpret_cast<const uint32_t *>(w + n * (K / 2) + k8 / 2);
#pragma unroll
    for (int e = 0; e < 8; ++e)
      wb[r][k8 + e] =
          static_cast<_Float16>(static_cast<int>((q >> (4 * e)) & 15) - 8) * sc;
  }
  __syncthreads();
  if (m0 >= rows)
    return;
  hcdm_acc acc[kHcdmWmmaRowTiles][kHcdmUpBranches] = {};
  for (int k0 = 0; k0 < K; k0 += 16) {
    const int k = k0 + k_off;
    hcdm_frag b[kHcdmUpBranches];
#pragma unroll
    for (int c = 0; c < kHcdmUpBranches; ++c)
      __builtin_memcpy(&b[c], &wb[c * 16 + ln][k], sizeof(hcdm_frag));
#pragma unroll
    for (int t = 0; t < kHcdmWmmaRowTiles; ++t) {
      const int64_t a_row = m0 + t * 16 + ln;
      hcdm_frag a = {};
      if (a_row < rows)
        __builtin_memcpy(&a, s + a_row * K + k, sizeof(a));
#pragma unroll
      for (int c = 0; c < kHcdmUpBranches; ++c)
        acc[t][c] = HIPDNN_WMMA_F32_16X16X16_F16(a, b[c], acc[t][c]);
    }
  }
  const int h = h0 + ln;
#pragma unroll
  for (int t = 0; t < kHcdmWmmaRowTiles; ++t) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int64_t row = m0 + t * 16 + hipdnn_wmma_acc_row(pr, e);
      if (row >= rows || h >= hidden)
        continue;
      const __half *xr = x + row * kHcdmUpBranches * hidden;
      float sum = 0.f;
#pragma unroll
      for (int c = 0; c < kHcdmUpBranches; ++c)
        sum += __half2float(xr[c * hidden + h]) *
               hc_sigmoid<__half>(hc_round<__half>(acc[t][c][e]));
      mixed[row * hidden + h] = __float2half(sum * reduction_scale);
    }
  }
#else
  (void)s;
  (void)w;
  (void)scales;
  (void)x;
  (void)mixed;
  (void)rows;
  (void)hidden;
  (void)K;
  (void)reduction_scale;
#endif
}

// Prefill: split the down projection's rows into the ScaledSiLU input of the
// up projection and the raw branch gate.
__global__ void hcdm_split_kernel(const __half *__restrict__ d,
                                  __half *__restrict__ s,
                                  __half *__restrict__ gate, int64_t rows,
                                  int mix, int branches, float silu_scale) {
  const int width = mix + branches;
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * width)
    return;
  const int64_t row = i / width;
  const int col = static_cast<int>(i - row * width);
  const float v = __half2float(d[i]);
  if (col < mix)
    s[row * mix + col] = __float2half(hcdm_scaled_silu(v, silu_scale));
  else
    gate[row * branches + col - mix] = d[i];
}

} // namespace

extern "C" int hip_hc_dynamic_mix_decode_supported(int64_t branches,
                                                   int64_t hidden, int64_t mix,
                                                   int64_t block_size) {
  const int64_t down_k = branches * hidden;
  return branches == kHcdmUpBranches && block_size == 32 && hidden > 0 &&
                 mix > 0 && down_k % 32 == 0 &&
                 down_k <= 32 * 32 * kHcdmDownWaves * kHcdmDownMaxBlocks &&
                 mix % 32 == 0 &&
                 mix <= 32 * kHcdmUpLanes * kHcdmUpMaxBlocks
             ? 1
             : 0;
}

extern "C" int hip_hc_dynamic_mix_decode(
    void *stream, const void *streams, const void *w_down,
    const void *s_down, const void *w_up, const void *s_up, void *s_scratch,
    void *mixed, void *gate, int64_t branches, int64_t hidden, int64_t mix,
    float silu_scale, float reduction_scale) {
  if (!hip_hc_dynamic_mix_decode_supported(branches, hidden, mix, 32) ||
      !streams || !w_down || !s_down || !w_up || !s_up || !s_scratch ||
      !mixed || !gate)
    return -1;
  hipStream_t hs = static_cast<hipStream_t>(stream);
  const int down_rows = static_cast<int>(mix + branches);
  const int down_k = static_cast<int>(branches * hidden);
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      hcdm_down_kernel,
      dim3(static_cast<unsigned>((down_rows + kHcdmDownRows - 1) /
                                 kHcdmDownRows)),
      dim3(kHcdmDownThreads), static_cast<size_t>(down_k) * 2, hs,
      static_cast<const __half *>(streams),
      static_cast<const uint8_t *>(w_down),
      static_cast<const __half *>(s_down), static_cast<__half *>(s_scratch),
      static_cast<__half *>(gate), down_rows, static_cast<int>(mix), down_k,
      silu_scale);
  hipLaunchKernelGGL(
      hcdm_up_premix_kernel,
      dim3(static_cast<unsigned>((hidden + kHcdmUpHidden - 1) /
                                 kHcdmUpHidden)),
      dim3(kHcdmUpThreads), 0, hs, static_cast<const __half *>(s_scratch),
      static_cast<const uint8_t *>(w_up), static_cast<const __half *>(s_up),
      static_cast<const __half *>(streams), static_cast<__half *>(mixed),
      static_cast<int>(hidden), static_cast<int>(mix), reduction_scale);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_hc_dynamic_mix_decode failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

extern "C" int hip_hc_dynamic_mix_up_premix(
    void *stream, const void *s, const void *w_up, const void *s_up,
    const void *streams, void *mixed, int64_t rows, int64_t branches,
    int64_t hidden, int64_t mix, int64_t block_size, float reduction_scale) {
  if (hipdnn_device_is_wave64() || branches != kHcdmUpBranches ||
      block_size != 32 || mix % 32 != 0 || mix > kHcdmWmmaMaxK ||
      hidden % 16 != 0 || rows < 0 || !s || !w_up || !s_up || !streams ||
      !mixed)
    return -1;
  if (rows == 0)
    return 0;
  constexpr int64_t kBlockRows = 16 * kHcdmWmmaRowTiles * kHcdmWmmaWaves;
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      hcdm_up_premix_wmma_kernel,
      dim3(static_cast<unsigned>(hidden / 16),
           static_cast<unsigned>((rows + kBlockRows - 1) / kBlockRows)),
      dim3(kHcdmWmmaWaves * 32), 0, static_cast<hipStream_t>(stream),
      static_cast<const __half *>(s), static_cast<const uint8_t *>(w_up),
      static_cast<const __half *>(s_up), static_cast<const __half *>(streams),
      static_cast<__half *>(mixed), rows, static_cast<int>(hidden),
      static_cast<int>(mix), reduction_scale);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr,
            "[custom_kernels] hip_hc_dynamic_mix_up_premix failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

extern "C" int hip_hc_dynamic_mix_split(void *stream, const void *d, void *s,
                                        void *gate, int64_t rows, int64_t mix,
                                        int64_t branches, float silu_scale) {
  if (!d || !s || !gate || rows < 0 || mix <= 0 || branches <= 0)
    return -1;
  const int64_t n = rows * (mix + branches);
  if (n == 0)
    return 0;
  constexpr int kThreads = 256;
  (void)hipGetLastError();
  hipLaunchKernelGGL(hcdm_split_kernel,
                     dim3(static_cast<unsigned>((n + kThreads - 1) / kThreads)),
                     dim3(kThreads), 0, static_cast<hipStream_t>(stream),
                     static_cast<const __half *>(d), static_cast<__half *>(s),
                     static_cast<__half *>(gate), rows, static_cast<int>(mix),
                     static_cast<int>(branches), silu_scale);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_hc_dynamic_mix_split failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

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
