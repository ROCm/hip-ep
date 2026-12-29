/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * RMS normalization (ONNX RMSNormalization / SimplifiedLayerNormalization):
 * per-row root-mean-square normalization followed by an elementwise scale.
 *
 *   y = x * rsqrt(mean(x^2) + epsilon) * scale
 *
 * Layout: input is reshaped as `[outer, norm_size]` on the host, where
 *         norm_size is the ONNX reduction width (the product of the input
 *         dims from `axis` on) and outer = input_num_elements / norm_size.
 *         `scale` holds `scale_rows` gain vectors of that width; row r uses
 *         group r % scale_rows. scale_rows == 1 is the ordinary case where
 *         every row shares one gain vector.
 *
 * Algorithm: one block per row, two passes with a shared-memory block
 * reduction.
 *   Pass A: each block sums x^2 over `norm_size`, in FP32.
 *   Pass B: each thread writes y in the input dtype, using FP32 math.
 *
 * FP32 accumulation is not optional: a 4096-wide sum of squares in FP16
 * saturates well before the row ends.
 *
 * The VEC2 template parameter selects a packed __half2 body. RMS norm is
 * memory-bound, so 2-wide loads/stores are the main lever; the launcher picks
 * it only when norm_size is even and every pointer is 4-byte aligned.
 *
 * Structurally mirrors layer_norm_kernel.hip (same block size, same reduction
 * shape) minus the mean subtraction and the bias term.
 */

#include "hip_custom_kernels.h"
#include "reduce_rows.h"
#include "debug_log.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cstdio>
#include <type_traits>

static constexpr int kRmsNormBlockSize = 256;

namespace {

__device__ inline float rms_load(const float *p) { return *p; }
__device__ inline float rms_load(const __half *p) { return __half2float(*p); }

// True for a norm that absorbed a Cast: it writes f16 and reads some other type.
template <typename TO, typename... TIn>
inline constexpr bool kRmsFoldedCast =
    std::is_same<TO, __half>::value &&
    !(std::is_same<TIn, __half>::value && ...);

// FOLDED_CAST rounds v to f32 before it converts, as the f32 norm and the Cast
// it replaces did. Without it the compiler may fuse the last multiply with the
// conversion into a single-rounded v_fma_mixlo_f16, which is how the all-f16
// kernels have always stored; keep it off for them.
template <bool FOLDED_CAST = false>
__device__ inline void rms_store(float *p, float v) {
  *p = v;
}
template <bool FOLDED_CAST = false>
__device__ inline void rms_store(__half *p, float v) {
#ifdef __AMDGCN__
  if constexpr (FOLDED_CAST)
    asm("" : "+v"(v));
#endif
  *p = __float2half(v);
}

// Block-wide sum. Every thread supplies a partial; every thread gets the total.
__device__ inline float rms_block_sum(float partial, float *s_reduce) {
  s_reduce[threadIdx.x] = partial;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
      s_reduce[threadIdx.x] += s_reduce[threadIdx.x + stride];
    __syncthreads();
  }
  return s_reduce[0];
}

// One block per row. blockDim.x == kRmsNormBlockSize.
// VEC2 requires norm_size % 2 == 0 and 4-byte aligned rows; the launcher
// guarantees both before selecting this instantiation.
// Input, scale and output each have their own element type so the Casts of
// an fp16 model that normalizes in fp32 fold into the norm.
template <typename TI, typename TS, typename TO, bool VEC2>
__device__ __forceinline__ void hip_rms_norm_device(
    const TI *__restrict__ input, const TS *__restrict__ scale,
    TO *__restrict__ output, int64_t outer, int64_t norm_size,
    int64_t scale_rows, float epsilon) {
  static_assert(!VEC2 || (std::is_same<TI, __half>::value &&
                          std::is_same<TS, __half>::value &&
                          std::is_same<TO, __half>::value),
                "the packed body is fp16-only");
  int64_t row = blockIdx.x;
  if (row >= outer)
    return;

  const TI *x_row = input + row * norm_size;
  TO *y_row = output + row * norm_size;
  // A scale that spans several rows (grouped norm: scale [G, D] against input
  // [N, G, D] with axis = -1) tiles over the row index, and row-major order
  // makes the group the fastest-varying leading dim -- hence r % scale_rows.
  const TS *g_row = scale + (row % scale_rows) * norm_size;

  __shared__ float s_reduce[kRmsNormBlockSize];
  __shared__ float s_inv_rms;

  float local_sumsq = 0.0f;

  if constexpr (VEC2) {
    const int64_t norm_size2 = norm_size / 2;
    const __half2 *x2 = reinterpret_cast<const __half2 *>(x_row);
    for (int64_t i = threadIdx.x; i < norm_size2; i += blockDim.x) {
      float2 v = __half22float2(x2[i]);
      local_sumsq += v.x * v.x + v.y * v.y;
    }
  } else {
    for (int64_t i = threadIdx.x; i < norm_size; i += blockDim.x) {
      float v = rms_load(x_row + i);
      local_sumsq += v * v;
    }
  }

  float sumsq = rms_block_sum(local_sumsq, s_reduce);
  if (threadIdx.x == 0)
    s_inv_rms = rsqrtf(sumsq / static_cast<float>(norm_size) + epsilon);
  __syncthreads();

  const float inv_rms = s_inv_rms;

  if constexpr (VEC2) {
    const int64_t norm_size2 = norm_size / 2;
    const __half2 *x2 = reinterpret_cast<const __half2 *>(x_row);
    const __half2 *g2 = reinterpret_cast<const __half2 *>(g_row);
    __half2 *y2 = reinterpret_cast<__half2 *>(y_row);
    for (int64_t i = threadIdx.x; i < norm_size2; i += blockDim.x) {
      float2 v = __half22float2(x2[i]);
      float2 g = __half22float2(g2[i]);
      float2 r;
      r.x = v.x * inv_rms * g.x;
      r.y = v.y * inv_rms * g.y;
      y2[i] = __float22half2_rn(r);
    }
  } else {
    for (int64_t i = threadIdx.x; i < norm_size; i += blockDim.x) {
      float v = rms_load(x_row + i);
      float g = rms_load(g_row + i);
      rms_store<kRmsFoldedCast<TO, TI, TS>>(y_row + i, v * inv_rms * g);
    }
  }
}

template <typename TI, typename TS, typename TO, bool VEC2>
__global__ void hip_rms_norm_kernel(const TI *__restrict__ input,
                                    const TS *__restrict__ scale,
                                    TO *__restrict__ output, int64_t outer,
                                    int64_t norm_size, int64_t scale_rows,
                                    float epsilon) {
  hip_rms_norm_device<TI, TS, TO, VEC2>(input, scale, output, outer, norm_size,
                                        scale_rows, epsilon);
}

// Unlike the output and the scale, a residual operand may be only 2-byte
// aligned; the copy compiles to one 4-byte load.
__device__ inline float2 rms_load2(const __half *p) {
  __half2 v;
  __builtin_memcpy(&v, p, sizeof(v));
  return __half22float2(v);
}

// Element i of x + k [+ bias], rounded to TSum as a separate add stores it.
template <typename TSum, typename TI, typename TK>
__device__ inline float rms_rounded_sum(const TI *x, const TK *k,
                                        const TK *bias, int64_t i) {
  float v = rms_load(x + i) + rms_load(k + i);
  if (bias)
    v += rms_load(bias + i);
  if constexpr (std::is_same<TSum, __half>::value)
    v = __half2float(__float2half(v));
  return v;
}

// rms_rounded_sum of the fp16 elements 2i and 2i + 1.
__device__ inline float2 rms_rounded_sum2(const __half *x, const __half *k,
                                          const __half *bias, int64_t i) {
  const float2 a = rms_load2(x + 2 * i);
  const float2 b = rms_load2(k + 2 * i);
  float2 v = make_float2(a.x + b.x, a.y + b.y);
  if (bias) {
    const float2 c = rms_load2(bias + 2 * i);
    v.x += c.x;
    v.y += c.y;
  }
  return __half22float2(__float22half2_rn(v));
}

// rms_block_sum of a 256-thread block with one barrier: LDS joins the waves as
// the tree's strides 128, 64 and 32 do, a wave shuffle does the rest. Every
// lane gets the total. The s_reduce contents may not be reused.
__device__ inline float rms_block_sum_shfl(float partial, float *s_reduce) {
  static_assert(kRmsNormBlockSize == 256, "eight waves of 32");
  s_reduce[threadIdx.x] = partial;
  __syncthreads();
  const float *p = s_reduce + threadIdx.x % 32;
  float sum = ((p[0] + p[128]) + (p[64] + p[192])) +
              ((p[32] + p[160]) + (p[96] + p[224]));
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    sum += __shfl_down(sum, offset, 32);
  return __shfl(sum, 0, 32);
}

// hip.add followed by hip_rms_norm_kernel, with the bits of the two launches:
// the sum is rounded to TSum before the norm reads it, and the squares add in
// that kernel's order (same block size, pairing and tree). Keep the math of
// the two in step. `bias` and `sum_out` may be null.
// With MAXV > 0 a thread holds its share of the row, at most MAXV elements
// (pairs under VEC2), in registers, so the row is read once. MAXV == 0 takes
// any width and forms the sum again for the output pass.
template <typename TI, typename TK, typename TS, typename TO, typename TSum,
          bool VEC2, int MAXV>
__global__ __launch_bounds__(kRmsNormBlockSize) void hip_add_rms_norm_kernel(
    const TI *__restrict__ input, const TK *__restrict__ skip,
    const TS *__restrict__ scale, const TK *__restrict__ bias,
    TO *__restrict__ output, TSum *__restrict__ sum_out, int64_t outer,
    int64_t norm_size, float epsilon) {
  static_assert(!VEC2 || (std::is_same<TI, __half>::value &&
                          std::is_same<TK, __half>::value &&
                          std::is_same<TS, __half>::value &&
                          std::is_same<TO, __half>::value &&
                          std::is_same<TSum, __half>::value),
                "the packed body is fp16-only");
  using Elem = std::conditional_t<VEC2, float2, float>;
  const int64_t row = blockIdx.x;
  if (row >= outer)
    return;
  const TI *x_row = input + row * norm_size;
  const TK *k_row = skip + row * norm_size;
  TO *y_row = output + row * norm_size;
  TSum *sum_row = sum_out ? sum_out + row * norm_size : nullptr;
  const int64_t count = VEC2 ? norm_size / 2 : norm_size;
  __shared__ float s_reduce[kRmsNormBlockSize];

  auto load_sum = [&](int64_t i) -> Elem {
    if constexpr (VEC2)
      return rms_rounded_sum2(x_row, k_row, bias, i);
    else
      return rms_rounded_sum<TSum>(x_row, k_row, bias, i);
  };
  auto reload_sum = [&](int64_t i) -> Elem {
    if constexpr (VEC2)
      return rms_load2(sum_row + 2 * i);
    else
      return rms_load(sum_row + i);
  };
  auto load_scale = [&](int64_t i) -> Elem {
    if constexpr (VEC2)
      return rms_load2(scale + 2 * i);
    else
      return rms_load(scale + i);
  };
  auto store_sum = [&](int64_t i, Elem v) {
    if constexpr (VEC2)
      reinterpret_cast<__half2 *>(sum_row)[i] = __float22half2_rn(v);
    else
      rms_store(sum_row + i, v);
  };
  auto add_square = [](float acc, Elem v) {
    if constexpr (VEC2)
      acc += v.x * v.x + v.y * v.y;
    else
      acc += v * v;
    return acc;
  };
  auto store_norm = [&](int64_t i, Elem v, Elem g, float inv_rms) {
    if constexpr (VEC2) {
      float2 r;
      r.x = v.x * inv_rms * g.x;
      r.y = v.y * inv_rms * g.y;
      reinterpret_cast<__half2 *>(y_row)[i] = __float22half2_rn(r);
    } else {
      // The norm this replaces reads the stored sum.
      rms_store<kRmsFoldedCast<TO, TSum, TS>>(y_row + i, v * inv_rms * g);
    }
  };
  auto inverse_rms = [&](float partial) {
    const float sumsq = rms_block_sum_shfl(partial, s_reduce);
    return rsqrtf(sumsq / static_cast<float>(norm_size) + epsilon);
  };

  float local_sumsq = 0.0f;
  if constexpr (MAXV > 0) {
    Elem v[MAXV], g[MAXV];
#pragma unroll
    for (int j = 0; j < MAXV; ++j) {
      const int64_t i = threadIdx.x + static_cast<int64_t>(j) * blockDim.x;
      if (i < count) {
        v[j] = load_sum(i);
        g[j] = load_scale(i);
      }
    }
#pragma unroll
    for (int j = 0; j < MAXV; ++j) {
      const int64_t i = threadIdx.x + static_cast<int64_t>(j) * blockDim.x;
      if (i < count) {
        local_sumsq = add_square(local_sumsq, v[j]);
        if (sum_row)
          store_sum(i, v[j]);
      }
    }
    const float inv_rms = inverse_rms(local_sumsq);
#pragma unroll
    for (int j = 0; j < MAXV; ++j) {
      const int64_t i = threadIdx.x + static_cast<int64_t>(j) * blockDim.x;
      if (i < count)
        store_norm(i, v[j], g[j], inv_rms);
    }
  } else {
    for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
      const Elem v = load_sum(i);
      local_sumsq = add_square(local_sumsq, v);
      if (sum_row)
        store_sum(i, v);
    }
    const float inv_rms = inverse_rms(local_sumsq);
    for (int64_t i = threadIdx.x; i < count; i += blockDim.x)
      store_norm(i, sum_row ? reload_sum(i) : load_sum(i), load_scale(i),
                 inv_rms);
  }
}

// The norm of a chain of fp32 ops: x * x, hip.reduce_mean, + epsilon, hip.sqrt,
// hip.reciprocal, x * inv. Every step rounds to fp32 as the separate op did and
// the squares add in reduce_float_rows_kernel's order, so the result has the
// chain's bits. VEC is the vector width that kernel picks for the row.
template <typename TI, typename TS, typename TO, int VEC>
__global__ void hip_rms_norm_steps_kernel(const TI *__restrict__ input,
                                          const TS *__restrict__ scale,
                                          TO *__restrict__ output,
                                          int64_t outer, int64_t norm_size,
                                          int64_t scale_rows, float epsilon) {
#pragma clang fp contract(off)
  const int64_t row = blockIdx.x;
  if (row >= outer)
    return;
  const TI *x_row = input + row * norm_size;
  const TS *g_row = scale + (row % scale_rows) * norm_size;
  TO *y_row = output + row * norm_size;
  __shared__ float lds[32];
  __shared__ float s_inv_rms;

  const int64_t first = static_cast<int64_t>(threadIdx.x) * VEC;
  const int64_t step = static_cast<int64_t>(blockDim.x) * VEC;
  float sumsq = 0.0f;
  for (int64_t i = first; i < norm_size; i += step) {
#pragma unroll
    for (int v = 0; v < VEC; ++v) {
      const float x = rms_load(x_row + i + v);
      const float sq = x * x;
      sumsq += sq;
    }
  }
  sumsq = reduce_block_sum(sumsq, lds);
  if (threadIdx.x == 0) {
    const float mean = sumsq / static_cast<float>(norm_size);
    const float shifted = mean + epsilon;
    const float rms = sqrtf(shifted);
    s_inv_rms = 1.0f / rms;
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  for (int64_t i = first; i < norm_size; i += step) {
#pragma unroll
    for (int v = 0; v < VEC; ++v) {
      const float y = rms_load(x_row + i + v) * inv_rms;
      rms_store</*FOLDED_CAST=*/true>(y_row + i + v,
                                      y * rms_load(g_row + i + v));
    }
  }
}

// Elements 2 * i and 2 * i + 1 of a scale row. The f16 row is 4-byte aligned
// (rms_can_vectorize).
__device__ __forceinline__ float2 rms_load_pair(const __half *p, int i) {
  return __half22float2(reinterpret_cast<const __half2 *>(p)[i]);
}
__device__ __forceinline__ float2 rms_load_pair(const float *p, int i) {
  return make_float2(p[2 * i], p[2 * i + 1]);
}

// One logical wave per narrow row, eight rows per block. The shuffle tree
// reproduces the original 256-thread VEC2 reduction: unused lanes contributed
// zero, then offsets64/32 (width256) or32 (width128) joined each lane's pairs.
// Keep loaded pairs in registers for the output pass; no block barriers/LDS.
// The scale is f16, or f32 when it multiplied the norm in fp32.
template <int NORM, typename TS = __half>
__device__ __forceinline__ void hip_rms_norm_narrow_device(
    const __half *__restrict__ input, const TS *__restrict__ scale,
    __half *__restrict__ output, int64_t outer, int64_t scale_rows,
    float epsilon) {
  static_assert(NORM == 128 || NORM == 256, "narrow VEC2 reduction width");
  constexpr int kWave = 32;
  constexpr int kRowsPerBlock = 8;
  constexpr int kPairsPerLane = NORM / (2 * kWave);
  const int lane = threadIdx.x % kWave;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock +
                      threadIdx.x / kWave;
  if (row >= outer)
    return;
  const __half2 *x = reinterpret_cast<const __half2 *>(input + row * NORM);
  const TS *g = scale + (scale_rows == 1 ? 0 : row % scale_rows) * NORM;
  __half2 *y = reinterpret_cast<__half2 *>(output + row * NORM);
  float2 values[kPairsPerLane];
  float partial[kPairsPerLane];
#pragma unroll
  for (int i = 0; i < kPairsPerLane; ++i) {
    values[i] = __half22float2(x[lane + i * kWave]);
    // Match the existing per-thread half2 contribution before the tree.
    float local_sumsq = 0.0f;
    local_sumsq += values[i].x * values[i].x + values[i].y * values[i].y;
    partial[i] = local_sumsq;
  }
  float sumsq;
  if constexpr (NORM == 128)
    sumsq = partial[0] + partial[1];
  else
    sumsq = (partial[0] + partial[2]) + (partial[1] + partial[3]);
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    sumsq += __shfl_down(sumsq, offset, kWave);
  sumsq = __shfl(sumsq, 0, kWave);
  const float inv_rms = rsqrtf(sumsq / static_cast<float>(NORM) + epsilon);
#pragma unroll
  for (int i = 0; i < kPairsPerLane; ++i) {
    const float2 gain = rms_load_pair(g, lane + i * kWave);
    float2 result;
    result.x = values[i].x * inv_rms * gain.x;
    result.y = values[i].y * inv_rms * gain.y;
    y[lane + i * kWave] = __float22half2_rn(result);
  }
}

template <int NORM, typename TS = __half>
__global__ __launch_bounds__(256)
void hip_rms_norm_narrow_kernel(const __half *__restrict__ input,
                                const TS *__restrict__ scale,
                                __half *__restrict__ output, int64_t outer,
                                int64_t scale_rows, float epsilon) {
  hip_rms_norm_narrow_device<NORM>(input, scale, output, outer, scale_rows,
                                   epsilon);
}

// One block per row; blockDim.x is a power of two <= kRmsNormBlockSize.
// Per-tensor element types as in hip_rms_norm_kernel.
template <typename TI, typename TS, typename TG, typename TO, bool SILU>
__global__ void hip_gated_rms_norm_kernel(const TI *__restrict__ input,
                                          const TS *__restrict__ scale,
                                          const TG *__restrict__ gate,
                                          TO *__restrict__ output,
                                          int64_t outer, int64_t norm_size,
                                          float epsilon) {
  int64_t row = blockIdx.x;
  if (row >= outer) {
    return;
  }

  const TI *x_row = input + row * norm_size;
  const TG *z_row = gate + row * norm_size;
  TO *y_row = output + row * norm_size;

  __shared__ float s_reduce[kRmsNormBlockSize];
  __shared__ float s_inv_rms;

  float local_sumsq = 0.0f;
  for (int64_t i = threadIdx.x; i < norm_size; i += blockDim.x) {
    float v = rms_load(x_row + i);
    local_sumsq += v * v;
  }
  float sumsq = rms_block_sum(local_sumsq, s_reduce);
  if (threadIdx.x == 0) {
    s_inv_rms = rsqrtf(sumsq / static_cast<float>(norm_size) + epsilon);
  }
  __syncthreads();
  const float inv_rms = s_inv_rms;

  for (int64_t i = threadIdx.x; i < norm_size; i += blockDim.x) {
    float v = rms_load(x_row + i);
    float g = rms_load(scale + i);
    float z = rms_load(z_row + i);
    float act = 1.0f / (1.0f + expf(-z));
    if constexpr (SILU) {
      act *= z;
    }
    rms_store<kRmsFoldedCast<TO, TI, TS, TG>>(y_row + i, v * inv_rms * g * act);
  }
}

// hip_gated_rms_norm_kernel for 128-wide rows: one wave per row, eight rows
// per block, no LDS or barriers, and the row stays in registers for the output
// pass. Lane l holds elements l, l+32, l+64, l+96; pairing them as the
// 128-thread tree's first two strides do and then the shuffle tree reproduces
// that reduction exactly, so the results match the block kernel bit for bit.
template <typename T, bool SILU>
__global__ __launch_bounds__(256) void hip_gated_rms_norm_128_kernel(
    const T *__restrict__ input, const T *__restrict__ scale,
    const T *__restrict__ gate, T *__restrict__ output, int64_t outer,
    float epsilon) {
  constexpr int kWave = 32;
  constexpr int kRowsPerBlock = 8;
  constexpr int kNorm = 128;
  constexpr int kPerLane = kNorm / kWave;
  const int lane = threadIdx.x % kWave;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kRowsPerBlock +
                      threadIdx.x / kWave;
  if (row >= outer)
    return;
  const T *x_row = input + row * kNorm;
  const T *z_row = gate + row * kNorm;
  T *y_row = output + row * kNorm;
  float v[kPerLane];
  float sq[kPerLane];
#pragma unroll
  for (int i = 0; i < kPerLane; ++i)
    v[i] = rms_load(x_row + lane + i * kWave);
  float sumsq;
  {
#pragma clang fp contract(off)
#pragma unroll
    for (int i = 0; i < kPerLane; ++i)
      sq[i] = v[i] * v[i];
    sumsq = (sq[0] + sq[2]) + (sq[1] + sq[3]);
  }
#pragma unroll
  for (int offset = kWave / 2; offset > 0; offset >>= 1)
    sumsq += __shfl_down(sumsq, offset, kWave);
  sumsq = __shfl(sumsq, 0, kWave);
  const float inv_rms =
      rsqrtf(sumsq / static_cast<float>(kNorm) + epsilon);
#pragma unroll
  for (int i = 0; i < kPerLane; ++i) {
    const int h = lane + i * kWave;
    float g = rms_load(scale + h);
    float z = rms_load(z_row + h);
    float act = 1.0f / (1.0f + expf(-z));
    if constexpr (SILU) {
      act *= z;
    }
    rms_store(y_row + h, v[i] * inv_rms * g * act);
  }
}

// rms_block_sum with a trailing barrier, so the next reduction may reuse
// s_reduce while slower threads are still reading this total.
__device__ inline float rms_block_sum_reuse(float partial, float *s_reduce) {
  float total = rms_block_sum(partial, s_reduce);
  __syncthreads();
  return total;
}

// One block per (b, s, g) row; blockDim.x == kRmsNormBlockSize.
template <typename T>
__global__ void hip_engram_gate_kernel(
    const T *__restrict__ key, const T *__restrict__ query,
    const T *__restrict__ value, const T *__restrict__ key_scale,
    const T *__restrict__ query_scale, const T *__restrict__ conv_scale,
    T *__restrict__ output, T *__restrict__ normed, int64_t rows, int64_t hc,
    int64_t hidden, float epsilon) {
  int64_t row = blockIdx.x;
  if (row >= rows) {
    return;
  }
  const int64_t g = row % hc;
  const T *k_row = key + row * hidden;
  const T *q_row = query + row * hidden;
  const T *v_row = value + (row / hc) * hidden;
  const T *ks_row = key_scale + g * hidden;
  const T *qs_row = query_scale + g * hidden;
  T *o_row = output + row * hidden;

  __shared__ float s_reduce[kRmsNormBlockSize];
  __shared__ float s_gate;

  float k_sumsq = 0.0f;
  float q_sumsq = 0.0f;
  float dot_num = 0.0f;
  for (int64_t c = threadIdx.x; c < hidden; c += blockDim.x) {
    float k = rms_load(k_row + c);
    float q = rms_load(q_row + c);
    k_sumsq += k * k;
    q_sumsq += q * q;
    dot_num += k * rms_load(ks_row + c) * q * rms_load(qs_row + c);
  }
  k_sumsq = rms_block_sum_reuse(k_sumsq, s_reduce);
  q_sumsq = rms_block_sum_reuse(q_sumsq, s_reduce);
  dot_num = rms_block_sum_reuse(dot_num, s_reduce);

  if (threadIdx.x == 0) {
    const float h = static_cast<float>(hidden);
    const float k_inv = 1.0f / sqrtf(k_sumsq / h + epsilon);
    const float q_inv = 1.0f / sqrtf(q_sumsq / h + epsilon);
    const float dot = dot_num * k_inv * q_inv / sqrtf(h);
    float arg = 0.0f;
    if (dot != 0.0f) {
      const float magnitude = sqrtf(fmaxf(fabsf(dot), 1.0e-6f));
      arg = dot < 0.0f ? -magnitude : magnitude;
    }
    if (arg > 0.0f) {
      s_gate = 1.0f / (1.0f + expf(-arg));
    } else {
      const float e = expf(arg);
      s_gate = e / (1.0f + e);
    }
  }
  __syncthreads();
  const float gate = s_gate;

  // The second output normalizes the already-rounded first output.
  float o_sumsq = 0.0f;
  for (int64_t c = threadIdx.x; c < hidden; c += blockDim.x) {
    rms_store(o_row + c, gate * rms_load(v_row + c));
    float o = rms_load(o_row + c);
    o_sumsq += o * o;
  }
  if (normed == nullptr) {
    return;
  }

  o_sumsq = rms_block_sum(o_sumsq, s_reduce);
  const float o_inv = 1.0f / sqrtf(o_sumsq / static_cast<float>(hidden) +
                                   epsilon);
  const T *cs_row = conv_scale + g * hidden;
  T *n_row = normed + row * hidden;
  for (int64_t c = threadIdx.x; c < hidden; c += blockDim.x) {
    rms_store(n_row + c, rms_load(o_row + c) * o_inv * rms_load(cs_row + c));
  }
}

// Packed __half2 requires an even row and 4-byte aligned bases. Row starts stay
// aligned across rows when norm_size is even, so checking the bases is enough.
inline bool rms_can_vectorize(const void *input, const void *scale,
                              const void *output, int64_t norm_size) {
  if (norm_size % 2 != 0)
    return false;
  auto aligned = [](const void *p) {
    return (reinterpret_cast<uintptr_t>(p) % 4) == 0;
  };
  return aligned(input) && aligned(scale) && aligned(output);
}

} // namespace

#if defined(HIP_EP_DEVICE_ONLY)
extern "C" __global__ __launch_bounds__(256) void
hipep_native_rms_norm_narrow_128_f16(const __half *__restrict__ input,
                                     const __half *__restrict__ scale,
                                     __half *__restrict__ output, int64_t outer,
                                     int64_t scale_rows, float epsilon) {
  hip_rms_norm_narrow_device<128>(input, scale, output, outer, scale_rows,
                                  epsilon);
}

extern "C" __global__ __launch_bounds__(256) void
hipep_native_rms_norm_narrow_256_f16(const __half *__restrict__ input,
                                     const __half *__restrict__ scale,
                                     __half *__restrict__ output, int64_t outer,
                                     int64_t scale_rows, float epsilon) {
  hip_rms_norm_narrow_device<256>(input, scale, output, outer, scale_rows,
                                  epsilon);
}

extern "C" __global__ __launch_bounds__(kRmsNormBlockSize) void
hipep_native_rms_norm_vec2_f16(const __half *__restrict__ input,
                               const __half *__restrict__ scale,
                               __half *__restrict__ output, int64_t outer,
                               int64_t norm_size, int64_t scale_rows,
                               float epsilon) {
  hip_rms_norm_device<__half, __half, __half, true>(
      input, scale, output, outer, norm_size, scale_rows, epsilon);
}

extern "C" __global__ __launch_bounds__(kRmsNormBlockSize) void
hipep_native_rms_norm_f16(const __half *__restrict__ input,
                          const __half *__restrict__ scale,
                          __half *__restrict__ output, int64_t outer,
                          int64_t norm_size, int64_t scale_rows,
                          float epsilon) {
  hip_rms_norm_device<__half, __half, __half, false>(
      input, scale, output, outer, norm_size, scale_rows, epsilon);
}

extern "C" __global__ __launch_bounds__(kRmsNormBlockSize) void
hipep_native_rms_norm_f32(const float *__restrict__ input,
                          const float *__restrict__ scale,
                          float *__restrict__ output, int64_t outer,
                          int64_t norm_size, int64_t scale_rows,
                          float epsilon) {
  hip_rms_norm_device<float, float, float, false>(
      input, scale, output, outer, norm_size, scale_rows, epsilon);
}
#else // !defined(HIP_EP_DEVICE_ONLY)

// Keep the narrow launch local to the target chip.
static bool rms_narrow_enabled() {
#ifdef _WIN32
  char control[8];
  const auto n = GetEnvironmentVariableA("HIPDNN_RMS_QWEN_NARROW", control,
                                        sizeof(control));
  if (n > 0 && n < sizeof(control) && std::atoi(control) == 0) return false;
#else
  const char *control = std::getenv("HIPDNN_RMS_QWEN_NARROW");
  if (control && std::atoi(control) == 0) return false;
#endif
  thread_local int cached_device = -1;
  thread_local bool supported = false;
  int device = -1;
  if (hipGetDevice(&device) != hipSuccess) return false;
  if (device != cached_device) {
    hipDeviceProp_t prop{};
    supported = hipGetDeviceProperties(&prop, device) == hipSuccess &&
                std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0 &&
                (prop.gcnArchName[7] == '\0' || prop.gcnArchName[7] == ':');
    cached_device = device;
  }
  return supported;
}

// Whether f16 rows of this width take the one-wave-per-row kernel.
static bool rms_takes_narrow(int64_t outer, int64_t norm_size) {
  return outer >= 128 && (norm_size == 128 || norm_size == 256) &&
         rms_narrow_enabled();
}

template <typename TS>
static void launch_rms_norm_narrow(hipStream_t stream, const void *input,
                                   const void *scale, void *output,
                                   int64_t outer, int64_t norm_size,
                                   int64_t scale_rows, float epsilon) {
  const dim3 grid(static_cast<unsigned int>((outer + 7) / 8));
  const dim3 block(kRmsNormBlockSize);
  auto *x = static_cast<const __half *>(input);
  auto *g = static_cast<const TS *>(scale);
  auto *y = static_cast<__half *>(output);
  if (norm_size == 128)
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_rms_norm_narrow_kernel<128, TS>),
                       grid, block, 0, stream, x, g, y, outer, scale_rows,
                       epsilon);
  else
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_rms_norm_narrow_kernel<256, TS>),
                       grid, block, 0, stream, x, g, y, outer, scale_rows,
                       epsilon);
}

// All three tensors share hip_dtype: the packed and narrow fast paths live here.
static int hip_rms_norm_uniform(void *stream, const void *input,
                                const void *scale, void *output, int64_t outer,
                                int64_t norm_size, int64_t scale_rows,
                                float epsilon, int hip_dtype) {
  if (outer <= 0 || norm_size <= 0)
    return 0;
  if (scale_rows <= 0) {
    fprintf(stderr, "[custom_kernels] hip_rms_norm: scale_rows=%lld\n",
            (long long)scale_rows);
    return -1;
  }

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  dim3 grid(static_cast<unsigned int>(outer));
  dim3 block(kRmsNormBlockSize);

  // Clear any error left sticky by a prior kernel whose launcher didn't check
  // its own status, so the hipGetLastError() below attributes a failure to THIS
  // launch only (otherwise an upstream error is misreported as
  // "hip_rms_norm launch failed").
  (void)hipGetLastError();

  const bool vec2 =
      (hip_dtype == HIP_DTYPE_FLOAT16) &&
      rms_can_vectorize(input, scale, output, norm_size);

  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_rms_norm: dtype=%d, outer=%lld, norm_size=%lld, "
      "scale_rows=%lld, epsilon=%f, vec2=%s\n",
      hip_dtype, (long long)outer, (long long)norm_size, (long long)scale_rows,
      epsilon, vec2 ? "yes" : "no");

  const bool narrow = vec2 && rms_takes_narrow(outer, norm_size);
  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] rms_narrow: dtype=%d outer=%lld width=%lld "
      "scale_rows=%lld vec2=%d narrow=%d\n",
      hip_dtype, (long long)outer, (long long)norm_size, (long long)scale_rows,
      (int)vec2, (int)narrow);
  if (hip_dtype == HIP_DTYPE_FLOAT16) {
    if (narrow) {
      launch_rms_norm_narrow<__half>(hip_stream, input, scale, output, outer,
                                     norm_size, scale_rows, epsilon);
    } else if (vec2) {
      hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_rms_norm_kernel<__half, __half,
                                                             __half, true>),
                         grid, block, 0, hip_stream,
                         static_cast<const __half *>(input),
                         static_cast<const __half *>(scale),
                         static_cast<__half *>(output), outer, norm_size,
                         scale_rows, epsilon);
    } else {
      hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_rms_norm_kernel<__half, __half,
                                                             __half, false>),
                         grid, block, 0, hip_stream,
                         static_cast<const __half *>(input),
                         static_cast<const __half *>(scale),
                         static_cast<__half *>(output), outer, norm_size,
                         scale_rows, epsilon);
    }
  } else if (hip_dtype == HIP_DTYPE_FLOAT32) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(hip_rms_norm_kernel<float, float, float,
                                                           false>),
                       grid, block, 0, hip_stream,
                       static_cast<const float *>(input),
                       static_cast<const float *>(scale),
                       static_cast<float *>(output), outer, norm_size,
                       scale_rows, epsilon);
  } else {
    fprintf(stderr, "[custom_kernels] hip_rms_norm: unsupported dtype=%d\n",
            hip_dtype);
    return -1;
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_rms_norm launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

namespace {

template <typename T> struct RmsElem {
  using type = T;
};

// Calls f(RmsElem<T>{}) for the element type of an FP16/FP32 dtype; false
// for any other dtype.
template <typename F> bool rms_with_elem(int hip_dtype, F &&f) {
  if (hip_dtype == HIP_DTYPE_FLOAT16) {
    f(RmsElem<__half>{});
    return true;
  }
  if (hip_dtype == HIP_DTYPE_FLOAT32) {
    f(RmsElem<float>{});
    return true;
  }
  return false;
}

template <typename TI, typename TS, typename TG, typename TO>
void launch_gated_block(hipStream_t stream, dim3 grid, dim3 block, bool silu,
                        const void *input, const void *scale, const void *gate,
                        void *output, int64_t outer, int64_t norm_size,
                        float epsilon) {
  auto *x = static_cast<const TI *>(input);
  auto *s = static_cast<const TS *>(scale);
  auto *z = static_cast<const TG *>(gate);
  auto *y = static_cast<TO *>(output);
  if (silu)
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(hip_gated_rms_norm_kernel<TI, TS, TG, TO, true>), grid,
        block, 0, stream, x, s, z, y, outer, norm_size, epsilon);
  else
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(hip_gated_rms_norm_kernel<TI, TS, TG, TO, false>),
        grid, block, 0, stream, x, s, z, y, outer, norm_size, epsilon);
}

} // namespace

// Any other FP16/FP32 combination: the scalar body with a type per tensor,
// or the narrow kernel for an f16 norm with an f32 scale.
static int hip_rms_norm_mixed(void *stream, const void *input,
                              const void *scale, void *output, int64_t outer,
                              int64_t norm_size, int64_t scale_rows,
                              float epsilon, int input_dtype, int scale_dtype,
                              int output_dtype) {
  if (outer <= 0 || norm_size <= 0)
    return 0;
  if (scale_rows <= 0) {
    fprintf(stderr, "[custom_kernels] hip_rms_norm_mixed: scale_rows=%lld\n",
            (long long)scale_rows);
    return -1;
  }
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  if (input_dtype == HIP_DTYPE_FLOAT16 && scale_dtype == HIP_DTYPE_FLOAT32 &&
      output_dtype == HIP_DTYPE_FLOAT16 &&
      rms_can_vectorize(input, scale, output, norm_size) &&
      rms_takes_narrow(outer, norm_size)) {
    launch_rms_norm_narrow<float>(hip_stream, input, scale, output, outer,
                                  norm_size, scale_rows, epsilon);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess)
      fprintf(stderr,
              "[custom_kernels] hip_rms_norm narrow launch failed: %s\n",
              hipGetErrorString(err));
    return static_cast<int>(err);
  }
  bool supported = false;
  rms_with_elem(input_dtype, [&](auto ti) {
    rms_with_elem(scale_dtype, [&](auto ts) {
      supported = rms_with_elem(output_dtype, [&](auto to) {
        using TI = typename decltype(ti)::type;
        using TS = typename decltype(ts)::type;
        using TO = typename decltype(to)::type;
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(hip_rms_norm_kernel<TI, TS, TO, false>),
            dim3(static_cast<unsigned int>(outer)), dim3(kRmsNormBlockSize), 0,
            hip_stream, static_cast<const TI *>(input),
            static_cast<const TS *>(scale), static_cast<TO *>(output), outer,
            norm_size, scale_rows, epsilon);
      });
    });
  });
  if (!supported) {
    fprintf(stderr,
            "[custom_kernels] hip_rms_norm_mixed: unsupported dtypes "
            "in/scale/out=%d/%d/%d\n",
            input_dtype, scale_dtype, output_dtype);
    return -1;
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_rms_norm_mixed launch failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

namespace {

template <typename TI, typename TK, typename TS, typename TO, typename TSum,
          bool VEC2>
void launch_add_rms_norm(hipStream_t stream, const void *input,
                         const void *skip, const void *scale, const void *bias,
                         void *output, void *sum_out, int64_t outer,
                         int64_t norm_size, float epsilon) {
  auto launch = [&](auto kernel) {
    hipLaunchKernelGGL(
        kernel, dim3(static_cast<unsigned int>(outer)),
        dim3(kRmsNormBlockSize), 0, stream, static_cast<const TI *>(input),
        static_cast<const TK *>(skip), static_cast<const TS *>(scale),
        static_cast<const TK *>(bias), static_cast<TO *>(output),
        static_cast<TSum *>(sum_out), outer, norm_size, epsilon);
  };
  const int64_t count = VEC2 ? norm_size / 2 : norm_size;
  if (count <= 4 * kRmsNormBlockSize)
    launch(hip_add_rms_norm_kernel<TI, TK, TS, TO, TSum, VEC2, 4>);
  else if (count <= 8 * kRmsNormBlockSize)
    launch(hip_add_rms_norm_kernel<TI, TK, TS, TO, TSum, VEC2, 8>);
  else if (count <= 16 * kRmsNormBlockSize)
    launch(hip_add_rms_norm_kernel<TI, TK, TS, TO, TSum, VEC2, 16>);
  else
    launch(hip_add_rms_norm_kernel<TI, TK, TS, TO, TSum, VEC2, 0>);
}

} // namespace

extern "C" int hip_add_rms_norm(void *stream, const void *input,
                                const void *skip, const void *scale,
                                const void *bias, void *output, void *sum_out,
                                int64_t outer, int64_t norm_size,
                                float epsilon, int input_dtype, int skip_dtype,
                                int scale_dtype, int output_dtype,
                                int sum_dtype) {
  if (outer <= 0 || norm_size <= 0)
    return 0;
  constexpr int kF16 = HIP_DTYPE_FLOAT16;
  constexpr int kF32 = HIP_DTYPE_FLOAT32;
  auto types = [&](int i, int k, int s, int o, int t) {
    return input_dtype == i && skip_dtype == k && scale_dtype == s &&
           output_dtype == o && sum_dtype == t;
  };
  hipStream_t s = static_cast<hipStream_t>(stream);
  // hip_rms_norm_uniform's choice for the tensors the separate norm would
  // read: the body decides the order of the sum. A sum that is not written
  // out would have lived in an aligned pool buffer.
  const bool vec2 =
      types(kF16, kF16, kF16, kF16, kF16) &&
      rms_can_vectorize(sum_out ? sum_out : scale, scale, output, norm_size);
  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_add_rms_norm: dtype in/skip/scale/out/sum="
      "%d/%d/%d/%d/%d, outer=%lld, norm_size=%lld, bias=%s, sum_out=%s, "
      "vec2=%s\n",
      input_dtype, skip_dtype, scale_dtype, output_dtype, sum_dtype,
      (long long)outer, (long long)norm_size, bias ? "yes" : "null",
      sum_out ? "yes" : "null", vec2 ? "yes" : "no");
  (void)hipGetLastError();
  if (vec2) {
    launch_add_rms_norm<__half, __half, __half, __half, __half, true>(
        s, input, skip, scale, bias, output, sum_out, outer, norm_size,
        epsilon);
  } else if (types(kF16, kF16, kF16, kF16, kF16)) {
    launch_add_rms_norm<__half, __half, __half, __half, __half, false>(
        s, input, skip, scale, bias, output, sum_out, outer, norm_size,
        epsilon);
  } else if (types(kF32, kF32, kF32, kF32, kF32)) {
    launch_add_rms_norm<float, float, float, float, float, false>(
        s, input, skip, scale, bias, output, sum_out, outer, norm_size,
        epsilon);
  } else if (types(kF32, kF16, kF16, kF16, kF32)) {
    launch_add_rms_norm<float, __half, __half, __half, float, false>(
        s, input, skip, scale, bias, output, sum_out, outer, norm_size,
        epsilon);
  } else if (types(kF16, kF16, kF32, kF16, kF16)) {
    launch_add_rms_norm<__half, __half, float, __half, __half, false>(
        s, input, skip, scale, bias, output, sum_out, outer, norm_size,
        epsilon);
  } else {
    fprintf(stderr,
            "[custom_kernels] hip_add_rms_norm: unsupported dtypes "
            "in/skip/scale/out/sum=%d/%d/%d/%d/%d\n",
            input_dtype, skip_dtype, scale_dtype, output_dtype, sum_dtype);
    return -1;
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_add_rms_norm launch failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

extern "C" int hip_rms_norm_steps(void *stream, const void *input,
                                  const void *scale, void *output,
                                  int64_t outer, int64_t norm_size,
                                  int64_t scale_rows, float epsilon,
                                  int input_dtype, int scale_dtype,
                                  int output_dtype) {
  if (outer <= 0 || norm_size <= 0)
    return 0;
  // Outside this range hip.reduce_mean sums in another order: serially for a
  // shorter row, split across blocks for a longer one.
  if (norm_size <= HIP_RMS_NORM_STEPS_MIN_EXCLUSIVE ||
      norm_size >= HIP_RMS_NORM_STEPS_MAX_EXCLUSIVE || scale_rows <= 0) {
    fprintf(stderr,
            "[custom_kernels] hip_rms_norm_steps: unsupported norm_size=%lld "
            "scale_rows=%lld\n",
            (long long)norm_size, (long long)scale_rows);
    return -1;
  }
  const int vec = norm_size % 4 == 0 ? 4 : norm_size % 2 == 0 ? 2 : 1;
  const dim3 grid(static_cast<unsigned int>(outer));
  const dim3 block(reduce_row_block_size(norm_size, vec));
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_rms_norm_steps: dtype in/scale/out=%d/%d/%d, "
      "outer=%lld, norm_size=%lld, vec=%d, block=%u\n",
      input_dtype, scale_dtype, output_dtype, (long long)outer,
      (long long)norm_size, vec, block.x);
  (void)hipGetLastError();
  bool supported = false;
  rms_with_elem(input_dtype, [&](auto ti) {
    rms_with_elem(scale_dtype, [&](auto ts) {
      supported = rms_with_elem(output_dtype, [&](auto to) {
        using TI = typename decltype(ti)::type;
        using TS = typename decltype(ts)::type;
        using TO = typename decltype(to)::type;
        auto *x = static_cast<const TI *>(input);
        auto *g = static_cast<const TS *>(scale);
        auto *y = static_cast<TO *>(output);
        if (vec == 4)
          hipLaunchKernelGGL(
              HIP_KERNEL_NAME(hip_rms_norm_steps_kernel<TI, TS, TO, 4>), grid,
              block, 0, hip_stream, x, g, y, outer, norm_size, scale_rows,
              epsilon);
        else if (vec == 2)
          hipLaunchKernelGGL(
              HIP_KERNEL_NAME(hip_rms_norm_steps_kernel<TI, TS, TO, 2>), grid,
              block, 0, hip_stream, x, g, y, outer, norm_size, scale_rows,
              epsilon);
        else
          hipLaunchKernelGGL(
              HIP_KERNEL_NAME(hip_rms_norm_steps_kernel<TI, TS, TO, 1>), grid,
              block, 0, hip_stream, x, g, y, outer, norm_size, scale_rows,
              epsilon);
      });
    });
  });
  if (!supported) {
    fprintf(stderr,
            "[custom_kernels] hip_rms_norm_steps: unsupported dtypes "
            "in/scale/out=%d/%d/%d\n",
            input_dtype, scale_dtype, output_dtype);
    return -1;
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_rms_norm_steps launch failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

static int hip_gated_rms_norm_uniform(void *stream, const void *input,
                                      const void *scale, const void *gate,
                                      void *output, int64_t outer,
                                      int64_t norm_size, int activation,
                                      float epsilon, int hip_dtype) {
  if (outer <= 0 || norm_size <= 0) {
    return 0;
  }

  // Size the block to the row so narrow groups (e.g. 128 wide) do not leave
  // most of a 256-thread block idle.
  int block_size = 32;
  while (block_size < norm_size && block_size < kRmsNormBlockSize) {
    block_size *= 2;
  }
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  dim3 grid(static_cast<unsigned int>(outer));
  dim3 block(block_size);
  const bool silu = activation == 1;

  (void)hipGetLastError();

  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_gated_rms_norm: dtype=%d, outer=%lld, "
      "norm_size=%lld, activation=%d, block=%d\n",
      hip_dtype, (long long)outer, (long long)norm_size, activation,
      block_size);

  // A decode-sized call (a few hundred rows) is launch-bound and stays on the
  // block kernel; the wave-per-row kernel pays off on prefill-sized grids.
  constexpr int64_t kMinNarrowRows = 4096;
  if (norm_size == 128 && outer >= kMinNarrowRows &&
      (hip_dtype == HIP_DTYPE_FLOAT16 || hip_dtype == HIP_DTYPE_FLOAT32)) {
    constexpr int64_t kRowsPerBlock = 8;
    const int64_t blocks = (outer + kRowsPerBlock - 1) / kRowsPerBlock;
    if (blocks > 0x7fffffff)
      return -1;
    dim3 narrow_grid(static_cast<unsigned int>(blocks));
    dim3 narrow_block(256);
    if (hip_dtype == HIP_DTYPE_FLOAT16) {
      auto *x = static_cast<const __half *>(input);
      auto *s = static_cast<const __half *>(scale);
      auto *z = static_cast<const __half *>(gate);
      auto *y = static_cast<__half *>(output);
      if (silu)
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(hip_gated_rms_norm_128_kernel<__half, true>),
            narrow_grid, narrow_block, 0, hip_stream, x, s, z, y, outer,
            epsilon);
      else
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(hip_gated_rms_norm_128_kernel<__half, false>),
            narrow_grid, narrow_block, 0, hip_stream, x, s, z, y, outer,
            epsilon);
    } else {
      auto *x = static_cast<const float *>(input);
      auto *s = static_cast<const float *>(scale);
      auto *z = static_cast<const float *>(gate);
      auto *y = static_cast<float *>(output);
      if (silu)
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(hip_gated_rms_norm_128_kernel<float, true>),
            narrow_grid, narrow_block, 0, hip_stream, x, s, z, y, outer,
            epsilon);
      else
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(hip_gated_rms_norm_128_kernel<float, false>),
            narrow_grid, narrow_block, 0, hip_stream, x, s, z, y, outer,
            epsilon);
    }
  } else if (hip_dtype == HIP_DTYPE_FLOAT16) {
    launch_gated_block<__half, __half, __half, __half>(
        hip_stream, grid, block, silu, input, scale, gate, output, outer,
        norm_size, epsilon);
  } else if (hip_dtype == HIP_DTYPE_FLOAT32) {
    launch_gated_block<float, float, float, float>(
        hip_stream, grid, block, silu, input, scale, gate, output, outer,
        norm_size, epsilon);
  } else {
    fprintf(stderr,
            "[custom_kernels] hip_gated_rms_norm: unsupported dtype=%d\n",
            hip_dtype);
    return -1;
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_gated_rms_norm launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

static int hip_gated_rms_norm_mixed(void *stream, const void *input,
                                    const void *scale, const void *gate,
                                    void *output, int64_t outer,
                                    int64_t norm_size, int activation,
                                    float epsilon, int input_dtype,
                                    int scale_dtype, int gate_dtype,
                                    int output_dtype) {
  if (outer <= 0 || norm_size <= 0)
    return 0;
  int block_size = 32;
  while (block_size < norm_size && block_size < kRmsNormBlockSize)
    block_size *= 2;
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  bool supported = false;
  rms_with_elem(input_dtype, [&](auto ti) {
    rms_with_elem(scale_dtype, [&](auto ts) {
      rms_with_elem(gate_dtype, [&](auto tg) {
        supported = rms_with_elem(output_dtype, [&](auto to) {
          launch_gated_block<typename decltype(ti)::type,
                             typename decltype(ts)::type,
                             typename decltype(tg)::type,
                             typename decltype(to)::type>(
              hip_stream, dim3(static_cast<unsigned int>(outer)),
              dim3(block_size), activation == 1, input, scale, gate, output,
              outer, norm_size, epsilon);
        });
      });
    });
  });
  if (!supported) {
    fprintf(stderr,
            "[custom_kernels] hip_gated_rms_norm_mixed: unsupported dtypes "
            "in/scale/gate/out=%d/%d/%d/%d\n",
            input_dtype, scale_dtype, gate_dtype, output_dtype);
    return -1;
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr,
            "[custom_kernels] hip_gated_rms_norm_mixed launch failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

// Equal dtypes keep the fast paths of hip_rms_norm_uniform; only a combination
// of different dtypes takes the generic body.
extern "C" int hip_rms_norm(void *stream, const void *input, const void *scale,
                            void *output, int64_t outer, int64_t norm_size,
                            int64_t scale_rows, float epsilon, int input_dtype,
                            int scale_dtype, int output_dtype) {
  if (input_dtype == scale_dtype && input_dtype == output_dtype)
    return hip_rms_norm_uniform(stream, input, scale, output, outer, norm_size,
                                scale_rows, epsilon, input_dtype);
  return hip_rms_norm_mixed(stream, input, scale, output, outer, norm_size,
                            scale_rows, epsilon, input_dtype, scale_dtype,
                            output_dtype);
}

extern "C" int hip_gated_rms_norm(void *stream, const void *input,
                                  const void *scale, const void *gate,
                                  void *output, int64_t outer,
                                  int64_t norm_size, int activation,
                                  float epsilon, int input_dtype,
                                  int scale_dtype, int gate_dtype,
                                  int output_dtype) {
  if (input_dtype == scale_dtype && input_dtype == gate_dtype &&
      input_dtype == output_dtype)
    return hip_gated_rms_norm_uniform(stream, input, scale, gate, output,
                                      outer, norm_size, activation, epsilon,
                                      input_dtype);
  return hip_gated_rms_norm_mixed(stream, input, scale, gate, output, outer,
                                  norm_size, activation, epsilon, input_dtype,
                                  scale_dtype, gate_dtype, output_dtype);
}

extern "C" int hip_engram_gate(void *stream, const void *key, const void *query,
                               const void *value, const void *key_scale,
                               const void *query_scale, const void *conv_scale,
                               void *output, void *normed, int64_t rows,
                               int64_t hc, int64_t hidden, float epsilon,
                               int hip_dtype) {
  if (rows <= 0 || hidden <= 0) {
    return 0;
  }
  if (hc <= 0 || (normed != nullptr && conv_scale == nullptr)) {
    fprintf(stderr,
            "[custom_kernels] hip_engram_gate: hc=%lld, normed without "
            "conv_scale=%d\n",
            (long long)hc, normed != nullptr && conv_scale == nullptr);
    return -1;
  }

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  dim3 grid(static_cast<unsigned int>(rows));
  dim3 block(kRmsNormBlockSize);

  (void)hipGetLastError();

  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_engram_gate: dtype=%d, rows=%lld, hc=%lld, "
      "hidden=%lld, normed=%s\n",
      hip_dtype, (long long)rows, (long long)hc, (long long)hidden,
      normed ? "yes" : "no");

  if (hip_dtype == HIP_DTYPE_FLOAT16) {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(hip_engram_gate_kernel<__half>), grid, block, 0,
        hip_stream, static_cast<const __half *>(key),
        static_cast<const __half *>(query), static_cast<const __half *>(value),
        static_cast<const __half *>(key_scale),
        static_cast<const __half *>(query_scale),
        static_cast<const __half *>(conv_scale), static_cast<__half *>(output),
        static_cast<__half *>(normed), rows, hc, hidden, epsilon);
  } else if (hip_dtype == HIP_DTYPE_FLOAT32) {
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(hip_engram_gate_kernel<float>), grid, block, 0,
        hip_stream, static_cast<const float *>(key),
        static_cast<const float *>(query), static_cast<const float *>(value),
        static_cast<const float *>(key_scale),
        static_cast<const float *>(query_scale),
        static_cast<const float *>(conv_scale), static_cast<float *>(output),
        static_cast<float *>(normed), rows, hc, hidden, epsilon);
  } else {
    fprintf(stderr, "[custom_kernels] hip_engram_gate: unsupported dtype=%d\n",
            hip_dtype);
    return -1;
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_engram_gate launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}
#endif // !defined(HIP_EP_DEVICE_ONLY)
