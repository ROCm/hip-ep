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
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>

namespace {
// Host dispatch only. The caller must serialize requests and set the variant
// before starting inference. No device kernel reads this state.
std::atomic<int> hc_variant{1024};
std::atomic<uint64_t> hc_hits{0}, hc_fallbacks{0};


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

template <typename T, bool QUANT = false>
__global__ void hip_hc_dynamic_loop(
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

  __shared__ float s_reduce[32];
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
  for (int off = 16; off > 0; off >>= 1)
    local_sumsq += __shfl_xor(local_sumsq, off, 32);
  const int lane = threadIdx.x & 31;
  const int wave = threadIdx.x / 32;
  if (lane == 0) s_reduce[wave] = local_sumsq;
  __syncthreads();
  if (wave == 0) {
    float v = lane < blockDim.x / 32 ? s_reduce[lane] : 0.f;
    for (int off = 16; off > 0; off >>= 1)
      v += __shfl_xor(v, off, 32);
    if (lane == 0) s_inv_rms = rsqrtf(v / float(hidden) + epsilon);
  }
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


// Scratch-free two-stage split. Each normalization block reduces the full
// residual but writes only its lane-aligned partition. Redundant RMS work is
// intentional: this is an experimental alternative, not a speed guarantee.
template <typename T, bool VECTOR>
__global__ void hip_hc_split_residual(
    const T *streams, const T *block_output, const T *gate, const T *stream_mix,
    T *residual, int64_t branches, int64_t hidden, int feature_gate,
    int gate_activation, int parts) {
  const int64_t br = blockIdx.x / parts;
  const int part = blockIdx.x % parts;
  const int64_t row = br / branches, c = br % branches;
  constexpr int N = VECTOR ? HcVec<T>::kN : 1;
  for (int64_t h = (int64_t(part)*blockDim.x + threadIdx.x)*N;
       h < hidden; h += int64_t(parts)*blockDim.x*N) {
    HcVec<T> result;
    HcVec<T> block_vec;
    if constexpr (VECTOR)
      block_vec = *reinterpret_cast<const HcVec<T> *>(block_output+row*hidden+h);
    for (int k=0;k<N;++k) {
      float base=0.f;
      if (!stream_mix) base=hc_load(streams+br*hidden+h+k);
      else for (int64_t src=0;src<branches;++src)
        base += hc_load(stream_mix+(row*branches+src)*branches+c) *
                hc_load(streams+(row*branches+src)*hidden+h+k);
      float g=hc_gate<T>(hc_load(gate+(feature_gate ? br*hidden+h+k : br)),gate_activation);
      float block_value;
      if constexpr (VECTOR) block_value=hc_load(&block_vec.v[k]);
      else block_value=hc_load(block_output+row*hidden+h);
      float y=hc_round<T>(base+g*block_value);
      if constexpr (VECTOR) hc_store(&result.v[k],y);
      else hc_store(residual+br*hidden+h,y);
    }
    if constexpr (VECTOR)
      *reinterpret_cast<HcVec<T> *>(residual+br*hidden+h)=result;
  }
}
template <typename T, bool QUANT>
__global__ void hip_hc_split_normalize(const T *residual,const T *scale,
    T *normed,int64_t branches,int64_t hidden,float epsilon,int parts,
    int8_t *a_quant,float *a_scale) {
  const int64_t br=blockIdx.x/parts, c=br%branches;
  const int part=blockIdx.x%parts;
  float sum=0.f;
  for(int64_t h=threadIdx.x;h<hidden;h+=blockDim.x) {
    float y=hc_load(residual+br*hidden+h); sum+=y*y;
  }
  __shared__ float partial[32], inv;
  for(int off=16;off>0;off>>=1) sum+=__shfl_xor(sum,off,32);
  int lane=threadIdx.x&31, wave=threadIdx.x/32;
  if(lane==0) partial[wave]=sum;
  __syncthreads();
  if(wave==0){
    float v=lane<blockDim.x/32?partial[lane]:0.f;
    for(int off=16;off>0;off>>=1) v+=__shfl_xor(v,off,32);
    if(lane==0) inv=rsqrtf(v/float(hidden)+epsilon);
  }
  __syncthreads();
  for(int64_t h=int64_t(part)*blockDim.x+threadIdx.x;h<hidden;
      h+=int64_t(parts)*blockDim.x){
    float v=hc_load(residual+br*hidden+h)*inv*hc_load(scale+c*hidden+h);
    hc_store(normed+br*hidden+h,v);
    if constexpr(QUANT) hc_quant32(hc_round<T>(v),br*hidden+h,a_quant,a_scale);
  }
}
// hip_hc_post_mix_norm_kernel for a few (row, branch) pairs, as at decode: a
// 1024-thread block per pair, thread t owning h = t + 1024 j (j < IT) in
// registers through the reduction, the scale loaded with the inputs. With
// 256 threads, a decode call's few blocks run 10 dependent load rounds per
// thread at hidden 2560. The sum of squares is reduced in another order, so
// normed may differ from the 256-thread kernel's by one fp16 ulp or a few
// fp32 ulps, so its value depends on the call's row count. residual does not.
constexpr int64_t kPostNormWideMaxBlocks = 64;

template <typename T, int NT, int IT, bool QUANT = false>
__global__ void __launch_bounds__(NT)
    hip_hc_post_mix_norm_wide_kernel(
        const T *__restrict__ streams, const T *__restrict__ block_output,
        const T *__restrict__ gate, const T *__restrict__ stream_mix,
        const T *__restrict__ scale, T *__restrict__ residual,
        T *__restrict__ normed, int64_t rows, int64_t branches, int64_t hidden,
        int feature_gate, int gate_activation, float epsilon,
        int8_t *__restrict__ a_quant = nullptr,
        float *__restrict__ a_scale = nullptr) {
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

constexpr int kHcRowMaxBranches = 4;
constexpr int kHcRowMaxThreads = 1024;

// hip_hc_post_mix_norm_kernel for the common case (no stream mix, one gate per
// branch) with one block per row: each thread owns CPT 16-byte chunks of
// hidden for every branch, so the streams and block output are read once, y
// stays in registers between the RMS reduction and the normalize, and the
// residual is not read back. Every output element is computed exactly as the
// per-branch kernel computes it; only the sum-of-squares order differs.
template <typename T, int CPT>
__global__ void hip_hc_post_mix_norm_row_kernel(
    const T *__restrict__ streams, const T *__restrict__ block_output,
    const T *__restrict__ gate, const T *__restrict__ scale,
    T *__restrict__ residual, T *__restrict__ normed, int64_t rows,
    int branches, int64_t hidden, int gate_activation, float epsilon) {
  constexpr int kN = HcVec<T>::kN;
  constexpr int kMaxWaves = kHcRowMaxThreads / 32;
  const int64_t row = static_cast<int64_t>(blockIdx.x);
  if (row >= rows)
    return;
  const int64_t chunks = hidden / kN;

  float branch_gate[kHcRowMaxBranches];
#pragma unroll
  for (int c = 0; c < kHcRowMaxBranches; ++c)
    branch_gate[c] = c < branches ? hc_gate<T>(hc_load(gate + row * branches + c),
                                               gate_activation)
                                  : 0.f;

  HcVec<T> y[CPT][kHcRowMaxBranches];
  float sumsq[kHcRowMaxBranches] = {};
#pragma unroll
  for (int j = 0; j < CPT; ++j) {
    const int64_t chunk = threadIdx.x + static_cast<int64_t>(j) * blockDim.x;
    const int64_t h0 = chunk * kN;
    if (chunk < chunks) {
      const HcVec<T> b = *reinterpret_cast<const HcVec<T> *>(
          block_output + row * hidden + h0);
#pragma unroll
      for (int c = 0; c < kHcRowMaxBranches; ++c) {
        if (c < branches) {
          const int64_t x_index = (row * branches + c) * hidden + h0;
          const HcVec<T> s =
              *reinterpret_cast<const HcVec<T> *>(streams + x_index);
#pragma unroll
          for (int k = 0; k < kN; ++k) {
            const float v = hc_round<T>(hc_load(&s.v[k]) +
                                        branch_gate[c] * hc_load(&b.v[k]));
            hc_store(&y[j][c].v[k], v);
            sumsq[c] += v * v;
          }
          *reinterpret_cast<HcVec<T> *>(residual + x_index) = y[j][c];
        }
      }
    }
  }

  __shared__ float s_partial[kHcRowMaxBranches][kMaxWaves];
  __shared__ float s_inv_rms[kHcRowMaxBranches];
  const int lane = threadIdx.x % warpSize;
  const int wave = threadIdx.x / warpSize;
  const int waves = (blockDim.x + warpSize - 1) / warpSize;
#pragma unroll
  for (int c = 0; c < kHcRowMaxBranches; ++c) {
    float v = sumsq[c];
    for (int offset = warpSize / 2; offset > 0; offset >>= 1)
      v += __shfl_xor(v, offset);
    if (lane == 0)
      s_partial[c][wave] = v;
  }
  __syncthreads();
  if (threadIdx.x < branches) {
    float total = 0.f;
    for (int w = 0; w < waves; ++w)
      total += s_partial[threadIdx.x][w];
    s_inv_rms[threadIdx.x] =
        rsqrtf(total / static_cast<float>(hidden) + epsilon);
  }
  __syncthreads();

#pragma unroll
  for (int j = 0; j < CPT; ++j) {
    const int64_t chunk = threadIdx.x + static_cast<int64_t>(j) * blockDim.x;
    const int64_t h0 = chunk * kN;
    if (chunk < chunks) {
#pragma unroll
      for (int c = 0; c < kHcRowMaxBranches; ++c) {
        if (c < branches) {
          const float inv_rms = s_inv_rms[c];
          const HcVec<T> sc =
              *reinterpret_cast<const HcVec<T> *>(scale + c * hidden + h0);
          HcVec<T> out;
#pragma unroll
          for (int k = 0; k < kN; ++k)
            hc_store(&out.v[k],
                     hc_load(&y[j][c].v[k]) * inv_rms * hc_load(&sc.v[k]));
          *reinterpret_cast<HcVec<T> *>(normed +
                                        (row * branches + c) * hidden + h0) =
              out;
        }
      }
    }
  }
}

// Launches the wide kernel when the call has few enough (row, branch) pairs
// and hidden fits 4 elements per thread; false leaves it to the 256-thread
// kernel. QUANT needs hidden % 32 == 0 so 32 aligned lanes own one group.
template <typename T, int NT, bool QUANT, typename Launch>
bool hc_wide_dispatch(int64_t hidden, Launch go) {
  if (hidden <= 1 * NT) return go(hip_hc_post_mix_norm_wide_kernel<T, NT, 1, QUANT> , NT);
  if (hidden <= 2 * NT) return go(hip_hc_post_mix_norm_wide_kernel<T, NT, 2, QUANT> , NT);
  if (hidden <= 3 * NT) return go(hip_hc_post_mix_norm_wide_kernel<T, NT, 3, QUANT> , NT);
  if (hidden <= 4 * NT) return go(hip_hc_post_mix_norm_wide_kernel<T, NT, 4, QUANT> , NT);
  if constexpr (NT == 512) { if (hidden <= 5 * NT) return go(hip_hc_post_mix_norm_wide_kernel<T, NT, 5, QUANT>, NT); }
  if constexpr (NT == 512) { if (hidden <= 6 * NT) return go(hip_hc_post_mix_norm_wide_kernel<T, NT, 6, QUANT>, NT); }
  if constexpr (NT == 512) { if (hidden <= 7 * NT) return go(hip_hc_post_mix_norm_wide_kernel<T, NT, 7, QUANT>, NT); }
  if constexpr (NT == 512) { if (hidden <= 8 * NT) return go(hip_hc_post_mix_norm_wide_kernel<T, NT, 8, QUANT>, NT); }
  return false;
}
template <typename T, bool QUANT>
bool launch_post_norm_wide(hipStream_t stream, const void *streams,
                           const void *block_output, const void *gate,
                           const void *stream_mix, const void *scale,
                           void *residual, void *normed, int64_t rows,
                           int64_t branches, int64_t hidden, int feature_gate,
                           int gate_activation, float epsilon,
                           void *a_quant = nullptr, void *a_scale = nullptr) {
  const int64_t blocks = rows * branches;
  const int selected = hc_variant.load(std::memory_order_relaxed);
  const int variant = selected == 0 ? 1024 : selected;
  if (blocks <= 0 || blocks > kPostNormWideMaxBlocks || hidden > 4096) {
    hc_fallbacks.fetch_add(1,std::memory_order_relaxed); return false;
  }
  auto go = [&](auto kernel, int threads) {
    hipLaunchKernelGGL(kernel, dim3(static_cast<unsigned>(blocks)),
                       dim3(threads), 0, stream,
                       static_cast<const T *>(streams),
                       static_cast<const T *>(block_output),
                       static_cast<const T *>(gate),
                       static_cast<const T *>(stream_mix),
                       static_cast<const T *>(scale), static_cast<T *>(residual),
                       static_cast<T *>(normed), rows, branches, hidden,
                       feature_gate, gate_activation, epsilon,
                       static_cast<int8_t *>(a_quant), static_cast<float *>(a_scale));
    hc_hits.fetch_add(1,std::memory_order_relaxed);
    return true;
  };
  if (variant == 1024) return hc_wide_dispatch<T,1024,QUANT>(hidden,go);
  if (variant == 512) return hc_wide_dispatch<T,512,QUANT>(hidden,go);
  if (variant >= 32 && variant <= 1024 && variant % 32 == 0)
    return go(hip_hc_dynamic_loop<T,QUANT>,variant);
  if (variant == 4097) // existing scalar fused kernel, explicit reference
    return go(hip_hc_post_mix_norm_kernel<T,QUANT>,256);
  const bool vector = variant == 4096+2;
  if (vector && (hidden % HcVec<T>::kN || !hc_aligned16(block_output) ||
                 !hc_aligned16(residual))) {
    hc_fallbacks.fetch_add(1,std::memory_order_relaxed); return false;
  }
  int parts = variant == 2048 ? 2 : variant == 4096 ? 4 : 1;
  if (variant == 2048 || variant == 4096 || vector) {
    int nt = vector ? 256 : 1024;
    auto r = static_cast<T *>(residual);
    if (vector)
      hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_hc_split_residual<T,true>),
          dim3(blocks*parts),dim3(nt),0,stream,static_cast<const T *>(streams),
          static_cast<const T *>(block_output),static_cast<const T *>(gate),
          static_cast<const T *>(stream_mix),r,branches,hidden,feature_gate,gate_activation,parts);
    else
      hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_hc_split_residual<T,false>),
          dim3(blocks*parts),dim3(nt),0,stream,static_cast<const T *>(streams),
          static_cast<const T *>(block_output),static_cast<const T *>(gate),
          static_cast<const T *>(stream_mix),r,branches,hidden,feature_gate,gate_activation,parts);
    // Keep launch failures visible to the outer launcher (do not clear error).
    if (hipPeekAtLastError() != hipSuccess) return true;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_hc_split_normalize<T,QUANT>),
        dim3(blocks*parts),dim3(nt),0,stream,r,static_cast<const T *>(scale),
        static_cast<T *>(normed),branches,hidden,epsilon,parts,
        static_cast<int8_t *>(a_quant),static_cast<float *>(a_scale));
    hc_hits.fetch_add(1,std::memory_order_relaxed); return true;
  }
  hc_fallbacks.fetch_add(1,std::memory_order_relaxed); return false;
}

template <typename T, int CPT>
void launch_post_norm_row(hipStream_t stream, const void *streams,
                          const void *block_output, const void *gate,
                          const void *scale, void *residual, void *normed,
                          int64_t rows, int64_t branches, int64_t hidden,
                          int gate_activation, float epsilon) {
  const int64_t chunks = hidden / HcVec<T>::kN;
  const int64_t per_thread = (chunks + CPT - 1) / CPT;
  const int threads = static_cast<int>((per_thread + 31) / 32 * 32);
  hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_hc_post_mix_norm_row_kernel<T, CPT>),
                     dim3(static_cast<unsigned>(rows)), dim3(threads), 0,
                     stream, static_cast<const T *>(streams),
                     static_cast<const T *>(block_output),
                     static_cast<const T *>(gate),
                     static_cast<const T *>(scale), static_cast<T *>(residual),
                     static_cast<T *>(normed), rows,
                     static_cast<int>(branches), hidden, gate_activation,
                     epsilon);
}

// True when launch_post_norm_row handled the call.
template <typename T>
bool try_launch_post_norm_row(hipStream_t stream, const void *streams,
                              const void *block_output, const void *gate,
                              const void *stream_mix, const void *scale,
                              void *residual, void *normed, int64_t rows,
                              int64_t branches, int64_t hidden,
                              int feature_gate, int gate_activation,
                              float epsilon) {
  constexpr int kN = HcVec<T>::kN;
  if (stream_mix != nullptr || feature_gate || branches > kHcRowMaxBranches ||
      hidden % kN != 0 || rows > 0x7fffffff || !hc_aligned16(streams) ||
      !hc_aligned16(block_output) || !hc_aligned16(scale) ||
      !hc_aligned16(residual) || !hc_aligned16(normed))
    return false;
  const int64_t chunks = hidden / kN;
  if (chunks <= kHcRowMaxThreads)
    launch_post_norm_row<T, 1>(stream, streams, block_output, gate, scale,
                               residual, normed, rows, branches, hidden,
                               gate_activation, epsilon);
  else if (chunks <= 2 * kHcRowMaxThreads)
    launch_post_norm_row<T, 2>(stream, streams, block_output, gate, scale,
                               residual, normed, rows, branches, hidden,
                               gate_activation, epsilon);
  else
    return false;
  return true;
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
  if (try_launch_post_norm_row<T>(stream, streams, block_output, gate,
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

 } // namespace

extern "C" HIP_KERNEL_API int hip_hc_set_variant(int variant) {
  if (!(variant == 0 || (variant >= 32 && variant <= 1024 && variant % 32 == 0)
        || variant == 2048 || variant == 4096 || variant == 4097 || variant == 4098))
    return -1;
  hc_hits.store(0); hc_fallbacks.store(0); hc_variant.store(variant);
  return 0;
}
extern "C" HIP_KERNEL_API int hip_hc_get_stats(uint64_t *hits, uint64_t *fallbacks) {
  if (!hits || !fallbacks) return -1;
  *hits = hc_hits.load(); *fallbacks = hc_fallbacks.load();
  return hc_variant.load();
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

namespace {

constexpr int kUpPreMixMaxK = 512;
constexpr int kUpPreMixMaxBranches = 16;
// (column, chunk) work items per block, up to four per thread.
constexpr int kUpPreMixMaxItems = 2048;
constexpr int kUpPreMixItemsPerThread = 4;
constexpr int kUpPreMixMaxThreads = kUpPreMixMaxItems / kUpPreMixItemsPerThread;
// A decode row or the rows of a speculative verify call.
constexpr int kUpPreMixMaxRows = 4;

// ScaledSiLU -> int4 MatMulNBits (K <= 512) -> HyperConnectionPreMix with a
// feature gate, for R fp16 rows. Block b owns hidden [32b, 32b + 32) of every
// branch: the 32 * branches GEMV columns c * hidden + h that its pre-mix
// outputs read, so the gate never leaves the block. The GEMV is
// matmul_nbits_gemv_m1_smallk_kernel's, applied to each row with the weights
// read once: a work item (column, chunk) reads one 16-byte chunk of 32
// weights, and a column's chunk partials are summed in chunk order. Each
// intermediate is rounded to fp16 where the unfused ops store it, so every
// row matches hip_swish, hip_matmul_nbits_m1_smallk and
// hip_hyper_connection_pre_mix(_quant) run on that row alone, bit for bit.
// Dynamic LDS: R * branches * (K + 64) floats, the chunk partials, gates and
// streams of every row.
template <int R>
__global__ __launch_bounds__(kUpPreMixMaxThreads) void hip_hc_up_pre_mix_kernel(
    const __half *__restrict__ x, const uint8_t *__restrict__ weights,
    const __half *__restrict__ scales, const __half *__restrict__ bias,
    const __half *__restrict__ streams, __half *__restrict__ output,
    int8_t *__restrict__ a_quant, float *__restrict__ a_scale, int K,
    int branches, int hidden, int bs_shift, float silu_alpha,
    float silu_scale, int gate_sigmoid, float reduction_scale) {
  constexpr int IPT = kUpPreMixItemsPerThread;
  // A chunk's 32 activations, 17 words apart: the chunks a wave reads at once
  // fall in different LDS banks.
  constexpr int kChunk = 34;
  constexpr int kRow = kUpPreMixMaxK / 32 * kChunk;
  __shared__ __align__(16) __half s_a[R * kRow];
  __shared__ float s_bias[32 * kUpPreMixMaxBranches];
  __shared__ float s_asum[R * (kUpPreMixMaxK / 32)];
  extern __shared__ float s_dyn[];

  const int tid = threadIdx.x;
  const int threads = blockDim.x;
  const int ch = K >> 5;
  const int cols = branches * 32;
  const int items = cols * ch;
  float *s_part = s_dyn;
  float *s_gate = s_part + R * items;
  float *s_streams = s_gate + R * cols;
  const int k_blocks = (K + (1 << bs_shift) - 1) >> bs_shift;
  const int h0 = blockIdx.x * 32;
  const int64_t n_cols = static_cast<int64_t>(branches) * hidden;

  // The launch gives each thread at most one activation and one pre-mix
  // column per row.
  __half xv[R];
#pragma unroll
  for (int r = 0; r < R; ++r)
    xv[r] = tid < K ? x[static_cast<int64_t>(r) * K + tid] : __half(0.f);

  // Thread t < per owns items t + per * i, i < IPT. per is a multiple of ch,
  // so they share chunk t % ch and its activations are read from LDS once.
  const int per = items / IPT;
  uint4 b[IPT];
  float sv[IPT];
#pragma unroll
  for (int it = 0; it < IPT; ++it) {
    const int item = tid + it * per;
    b[it] = make_uint4(0u, 0u, 0u, 0u);
    sv[it] = 0.f;
    if (tid < per) {
      const int col = item / ch;
      const int c = item - col * ch;
      const int64_t n = static_cast<int64_t>(col >> 5) * hidden + h0 + (col & 31);
      b[it] = reinterpret_cast<const uint4 *>(weights)[n * ch + c];
      sv[it] = __half2float(scales[n * k_blocks + ((c * 32) >> bs_shift)]);
    }
  }

  float stream_v[R], bias_v = 0.f;
#pragma unroll
  for (int r = 0; r < R; ++r)
    stream_v[r] = 0.f;
  if (tid < cols) {
    const int64_t n = static_cast<int64_t>(tid >> 5) * hidden + h0 + (tid & 31);
#pragma unroll
    for (int r = 0; r < R; ++r)
      stream_v[r] = hc_load(streams + r * n_cols + n);
    if (bias)
      bias_v = __half2float(bias[n]);
  }

  // hip_swish's scaledSwishKernel; input_scale 1 is its plain swishKernel.
  if (tid < K) {
    const float s = __half2float(__float2half(silu_scale));
    const float alpha = __half2float(__float2half(silu_alpha));
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const float z = __half2float(__float2half(s * __half2float(xv[r])));
      const float scaled = __half2float(__float2half(alpha * z));
      float sig = 1.f / (1.f + expf(-scaled));
      sig = __half2float(__float2half(sig));
      s_a[r * kRow + (tid >> 5) * kChunk + (tid & 31)] = __float2half(z * sig);
    }
  }
  // Only LDS is shared between the threads: __syncthreads() would also wait
  // for every weight read before the first chunk could be summed.
  HIPDNN_LDS_BARRIER();

  // A chunk's activation sum does not depend on the column: one per (row,
  // chunk), added in the order the GEMV kernel adds it.
  if (tid < R * ch) {
    const __half2 *a2 = reinterpret_cast<const __half2 *>(
        s_a + (tid / ch) * kRow + (tid % ch) * kChunk);
    float asum = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; j++) {
      const float2 av = __half22float2(a2[j]);
      asum += av.x + av.y;
    }
    s_asum[tid] = asum;
  }
  HIPDNN_LDS_BARRIER();

  if (tid < per) {
    const int c = tid % ch;
    __half2 a[R][16];
    float asum[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      const __half2 *a2 =
          reinterpret_cast<const __half2 *>(s_a + r * kRow + c * kChunk);
#pragma unroll
      for (int j = 0; j < 16; j++)
        a[r][j] = a2[j];
      asum[r] = s_asum[r * ch + c];
    }
#pragma unroll
    for (int it = 0; it < IPT; ++it) {
      // Byte j of the chunk holds weights 2j (low nibble) and 2j + 1 (high).
      const unsigned w[4] = {b[it].x, b[it].y, b[it].z, b[it].w};
      float acc[R];
#pragma unroll
      for (int r = 0; r < R; ++r)
        acc[r] = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; j++) {
#pragma unroll
        for (int h = 0; h < 4; h++) {
          const unsigned byte = (w[j] >> (8 * h)) & 0xFFu;
          const float lo = static_cast<float>(byte & 0xFu);
          const float hi = static_cast<float>(byte >> 4);
#pragma unroll
          for (int r = 0; r < R; ++r) {
            const float2 av = __half22float2(a[r][j * 4 + h]);
            acc[r] += av.x * lo + av.y * hi;
          }
        }
      }
#pragma unroll
      for (int r = 0; r < R; ++r)
        s_part[r * items + tid + it * per] =
            sv[it] * (acc[r] - 8.0f * asum[r]);
    }
  }
  if (tid < cols) {
#pragma unroll
    for (int r = 0; r < R; ++r)
      s_streams[r * cols + tid] = stream_v[r];
    s_bias[tid] = bias_v;
  }
  HIPDNN_LDS_BARRIER();

  for (int rc = tid; rc < R * cols; rc += threads) {
    const int r = rc / cols;
    const int col = rc - r * cols;
    const float *part = s_part + r * items + col * ch;
    float g = s_bias[col];
    for (int j = 0; j < ch; j++)
      g += part[j];
    s_gate[rc] = hc_round<__half>(g);
  }
  HIPDNN_LDS_BARRIER();

  // 32 aligned lanes per row, as hc_quant32 needs.
  if (tid < R * 32) {
    const int r = tid >> 5;
    const int lane = tid & 31;
    const int64_t i = static_cast<int64_t>(r) * hidden + h0 + lane;
    float sum = 0.f;
    for (int c = 0; c < branches; ++c) {
      float g = s_gate[r * cols + c * 32 + lane];
      if (gate_sigmoid)
        g = hc_sigmoid<__half>(g);
      sum += s_streams[r * cols + c * 32 + lane] * g;
    }
    hc_store(output + i, sum * reduction_scale);
    if (a_quant)
      hc_quant32(hc_round<__half>(sum * reduction_scale), i, a_quant, a_scale);
  }
}

} // namespace

extern "C" int hip_hyper_connection_up_pre_mix(
    void *stream, const void *x, const void *weights, const void *scales,
    const void *bias, const void *streams, void *output, void *a_quant,
    void *a_scale, int64_t rows, int64_t K, int64_t branches, int64_t hidden,
    int64_t block_size, double silu_alpha, double silu_scale,
    int gate_sigmoid, float reduction_scale) {
  if (!x || !weights || !scales || !streams || !output ||
      (a_quant == nullptr) != (a_scale == nullptr))
    return static_cast<int>(hipErrorInvalidValue);
  if (rows < 1 || rows > kUpPreMixMaxRows || K < 32 || K % 32 != 0 ||
      K > kUpPreMixMaxK || branches < 1 || branches > kUpPreMixMaxBranches ||
      hidden < 32 || hidden % 32 != 0 ||
      branches * (K / 32) * 32 > kUpPreMixMaxItems || block_size < 32 ||
      (block_size & (block_size - 1)) || K % block_size != 0)
    return static_cast<int>(hipErrorInvalidValue);
  const int items = static_cast<int>(branches * K);
  const int cols = static_cast<int>(branches * 32);
  const int per_items = items / kUpPreMixItemsPerThread;
  const int threads = (std::max({per_items, static_cast<int>(K), cols,
                                 static_cast<int>(rows * 32)}) +
                       31) /
                      32 * 32;
  const size_t lds =
      static_cast<size_t>(rows) * (items + 2 * cols) * sizeof(float);
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  auto go = [&](auto kernel) {
    hipLaunchKernelGGL(
        kernel, dim3(static_cast<unsigned>(hidden / 32)),
        dim3(static_cast<unsigned>(threads)), lds, hip_stream,
        static_cast<const __half *>(x), static_cast<const uint8_t *>(weights),
        static_cast<const __half *>(scales), static_cast<const __half *>(bias),
        static_cast<const __half *>(streams), static_cast<__half *>(output),
        static_cast<int8_t *>(a_quant), static_cast<float *>(a_scale),
        static_cast<int>(K), static_cast<int>(branches),
        static_cast<int>(hidden),
        __builtin_ctzll(static_cast<unsigned long long>(block_size)),
        static_cast<float>(silu_alpha), static_cast<float>(silu_scale),
        gate_sigmoid, reduction_scale);
  };
  (void)hipGetLastError();
  switch (rows) {
  case 1:
    go(hip_hc_up_pre_mix_kernel<1>);
    break;
  case 2:
    go(hip_hc_up_pre_mix_kernel<2>);
    break;
  case 3:
    go(hip_hc_up_pre_mix_kernel<3>);
    break;
  default:
    go(hip_hc_up_pre_mix_kernel<4>);
    break;
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_hyper_connection_up_pre_mix launch failed: "
            "%s\n",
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
          epsilon, a_quant, a_scale))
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
