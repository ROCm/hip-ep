/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Mul + ReduceSum in one kernel (`hip.mul_reduce_sum`).
//
//   output = reduce_sum(x * weights, axes)
//
// A weighted sum of sampled values, for example
//
//   x       [B, H, Q, K]   sampled values
//   weights [B, 1, Q, K]   weights, broadcast over H
//   output  [B, H, Q]
//
// Written as a Mul and a ReduceSum, the product goes through memory: it is
// written once and read back, a tensor as large as x. Here one thread owns an
// output element and reads x and the weights once. x may arrive as several
// buffers joined along the last axis; they are read in place, so the concat
// that would join them is not run either.
//
// The host collapses the shapes to [outer groups (<= 4), R, inner groups
// (<= 3)]: R is the product of the reduced dims. Each group is either matched
// or broadcast in `weights`, so its weights stride is the group's own or 0.
//  - I == 1 (no inner dims): a thread sums a row of R products, with 16-byte
//    loads when the row, the pointers and every buffer width allow it;
//  - I > 1: consecutive threads own consecutive inner positions and step over
//    the reduced axis, so each of the R reads is coalesced.
// The product is rounded to the element type, as the separate Mul would write
// it, and summed in f32 in index order. With a count output, the number of
// products with a non-zero magnitude is written as well, in the same pass.

#include "debug_log.h"
#include "hip_custom_kernels.h"

#include <cstdint>
#include <cstdio>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

constexpr int kMrsMaxInputs = 16;
constexpr int kMrsMaxOuter = 4;
constexpr int kMrsMaxInner = 3;
constexpr int kMrsBlock = 256;

template <typename IdxT> struct MrsParams {
  const void *xs[kMrsMaxInputs];
  // Column where buffer j starts in the joined row; begins[n] is the row width
  // R. Only the I == 1 kernels read them.
  IdxT begins[kMrsMaxInputs + 1];
  int numInputs;
  IdxT numOut;
  int numOuter;
  IdxT outerSize[kMrsMaxOuter];
  IdxT outerWStride[kMrsMaxOuter];
  IdxT reduce;      // R
  IdxT inner;       // I, the product of the inner groups
  IdxT wReduceStep; // weights stride of the reduced axis
  int numInner;
  IdxT innerSize[kMrsMaxInner];
  IdxT innerWStride[kMrsMaxInner];
};

__device__ __forceinline__ float mrsLoad(float v) { return v; }
__device__ __forceinline__ float mrsLoad(__half v) { return __half2float(v); }

// The product as the separate hip.mul would store it.
__device__ __forceinline__ float mrsProduct(float x, float w) { return x * w; }
__device__ __forceinline__ float mrsProduct(__half x, __half w) {
  return __half2float(__float2half(__half2float(x) * __half2float(w)));
}

__device__ __forceinline__ void mrsStore(float *p, float v) { *p = v; }
__device__ __forceinline__ void mrsStore(__half *p, float v) {
  *p = __float2half(v);
}

template <typename IdxT>
__device__ __forceinline__ IdxT mrsWeightsOffset(const MrsParams<IdxT> &p,
                                                  IdxT outer) {
  IdxT off = 0;
  for (int k = p.numOuter - 1; k >= 0; --k) {
    IdxT c = outer % p.outerSize[k];
    outer /= p.outerSize[k];
    off += c * p.outerWStride[k];
  }
  return off;
}

template <typename T, int V> union MrsVec {
  uint4 raw;
  T e[V];
};

// A product's contribution to the count: its magnitude is above zero, so a
// zero or a NaN is not counted.
__device__ __forceinline__ float mrsCounts(float p) {
  return fabsf(p) > 0.0f ? 1.0f : 0.0f;
}

// I == 1: one thread per output, a row of R products.
template <typename T, typename IdxT, bool kVector, bool kCount>
__global__ void __launch_bounds__(kMrsBlock)
    mul_reduce_rows_kernel(T *__restrict__ out, T *__restrict__ count,
                           const T *__restrict__ w, MrsParams<IdxT> p) {
  constexpr int V = 16 / sizeof(T);
  const IdxT stride = static_cast<IdxT>(gridDim.x) * kMrsBlock;
  for (IdxT o = static_cast<IdxT>(blockIdx.x) * kMrsBlock + threadIdx.x;
       o < p.numOut; o += stride) {
    const T *wrow = w + mrsWeightsOffset(p, o);
    float acc = 0.0f, nonZero = 0.0f;
    for (int j = 0; j < p.numInputs; ++j) {
      const IdxT begin = p.begins[j];
      const IdxT width = p.begins[j + 1] - begin;
      const T *xrow = static_cast<const T *>(p.xs[j]) + o * width;
      const T *wj = wrow + begin;
      if (kVector) {
        for (IdxT c = 0; c < width; c += V) {
          MrsVec<T, V> xv, wv;
          xv.raw = *reinterpret_cast<const uint4 *>(xrow + c);
          wv.raw = *reinterpret_cast<const uint4 *>(wj + c);
#pragma unroll
          for (int i = 0; i < V; ++i) {
            const float prod = mrsLoad(T(mrsProduct(xv.e[i], wv.e[i])));
            acc += prod;
            if (kCount)
              nonZero += mrsCounts(prod);
          }
        }
      } else {
        for (IdxT c = 0; c < width; ++c) {
          const float prod = mrsLoad(T(mrsProduct(xrow[c], wj[c])));
          acc += prod;
          if (kCount)
            nonZero += mrsCounts(prod);
        }
      }
    }
    mrsStore(out + o, acc);
    if (kCount)
      mrsStore(count + o, nonZero);
  }
}

// I > 1: consecutive threads own consecutive inner positions.
template <typename T, typename IdxT, bool kCount>
__global__ void __launch_bounds__(kMrsBlock)
    mul_reduce_strided_kernel(T *__restrict__ out, T *__restrict__ count,
                              const T *__restrict__ w, MrsParams<IdxT> p) {
  const T *x = static_cast<const T *>(p.xs[0]);
  const IdxT stride = static_cast<IdxT>(gridDim.x) * kMrsBlock;
  for (IdxT o = static_cast<IdxT>(blockIdx.x) * kMrsBlock + threadIdx.x;
       o < p.numOut; o += stride) {
    const IdxT outer = o / p.inner;
    IdxT i = o - outer * p.inner;
    const IdxT xi = outer * p.reduce * p.inner + i;
    IdxT wi = mrsWeightsOffset(p, outer);
    for (int k = p.numInner - 1; k >= 0; --k) {
      const IdxT c = i % p.innerSize[k];
      i /= p.innerSize[k];
      wi += c * p.innerWStride[k];
    }
    const T *xp = x + xi;
    const T *wp = w + wi;
    float acc = 0.0f, nonZero = 0.0f;
    for (IdxT r = 0; r < p.reduce; ++r) {
      const float prod = mrsLoad(T(mrsProduct(xp[r * p.inner], wp[r * p.wReduceStep])));
      acc += prod;
      if (kCount)
        nonZero += mrsCounts(prod);
    }
    mrsStore(out + o, acc);
    if (kCount)
      mrsStore(count + o, nonZero);
  }
}

bool aligned16(const void *p) {
  return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

template <typename T, typename IdxT, bool kCount>
int launchKernels(hipStream_t stream, T *out, T *count, const T *w,
                  MrsParams<IdxT> &p, bool vector, dim3 grid, dim3 block) {
  if (p.inner > 1)
    hipLaunchKernelGGL((mul_reduce_strided_kernel<T, IdxT, kCount>), grid,
                       block, 0, stream, out, count, w, p);
  else if (vector)
    hipLaunchKernelGGL((mul_reduce_rows_kernel<T, IdxT, true, kCount>), grid,
                       block, 0, stream, out, count, w, p);
  else
    hipLaunchKernelGGL((mul_reduce_rows_kernel<T, IdxT, false, kCount>), grid,
                       block, 0, stream, out, count, w, p);
  return 0;
}

template <typename T, typename IdxT>
int launchMulReduceSum(hipStream_t stream, void *output, void *countOutput,
                       const void *weights, MrsParams<IdxT> &p, bool vector) {
  int64_t blocks = (static_cast<int64_t>(p.numOut) + kMrsBlock - 1) / kMrsBlock;
  constexpr int64_t kMaxBlocks = int64_t{1} << 20;
  if (blocks > kMaxBlocks)
    blocks = kMaxBlocks;
  dim3 grid(static_cast<unsigned>(blocks)), block(kMrsBlock);
  T *out = static_cast<T *>(output);
  T *count = static_cast<T *>(countOutput);
  const T *w = static_cast<const T *>(weights);
  (void)hipGetLastError();
  if (count)
    launchKernels<T, IdxT, true>(stream, out, count, w, p, vector, grid, block);
  else
    launchKernels<T, IdxT, false>(stream, out, count, w, p, vector, grid,
                                  block);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

// The shape of one launch after the host has collapsed the axes.
struct MrsShape {
  int numOuter = 0;
  int64_t outerSize[kMrsMaxOuter], outerWStride[kMrsMaxOuter];
  int numInner = 0;
  int64_t innerSize[kMrsMaxInner], innerWStride[kMrsMaxInner];
  int64_t reduce = 1, inner = 1, wReduceStep = 1, numOut = 0, wElements = 1;
};

template <typename T>
int dispatch(hipStream_t stream, void *output, void *countOutput,
             const void *weights, int numInputs, const void *const *xPtrs,
             const int64_t *widths, const MrsShape &sh) {
  // 32-bit indices when every x and weights offset, and the grid-stride step
  // past the last output, fit.
  const bool narrow = sh.numOut * sh.reduce <= INT32_MAX &&
                      sh.wElements <= INT32_MAX &&
                      sh.numOut + (int64_t{1} << 20) * kMrsBlock <= UINT32_MAX;
  constexpr int V = 16 / sizeof(T);
  bool vector = sh.inner == 1 && sh.reduce % V == 0 && aligned16(weights);
  for (int j = 0; j < numInputs; ++j)
    vector = vector && widths[j] % V == 0 && aligned16(xPtrs[j]);

  auto fill = [&](auto &p) {
    int64_t begin = 0;
    for (int j = 0; j < numInputs; ++j) {
      p.xs[j] = xPtrs[j];
      p.begins[j] = begin;
      begin += widths[j];
    }
    p.begins[numInputs] = begin;
    p.numInputs = numInputs;
    p.numOut = sh.numOut;
    p.numOuter = sh.numOuter;
    for (int k = 0; k < sh.numOuter; ++k) {
      p.outerSize[k] = sh.outerSize[k];
      p.outerWStride[k] = sh.outerWStride[k];
    }
    p.reduce = sh.reduce;
    p.inner = sh.inner;
    p.wReduceStep = sh.wReduceStep;
    p.numInner = sh.numInner;
    for (int k = 0; k < sh.numInner; ++k) {
      p.innerSize[k] = sh.innerSize[k];
      p.innerWStride[k] = sh.innerWStride[k];
    }
  };
  if (narrow) {
    MrsParams<uint32_t> p{};
    fill(p);
    return launchMulReduceSum<T, uint32_t>(stream, output, countOutput,
                                           weights, p, vector);
  }
  MrsParams<int64_t> p{};
  fill(p);
  return launchMulReduceSum<T, int64_t>(stream, output, countOutput, weights,
                                        p, vector);
}

// Groups the axes in [from, to) that carry extent: neighbours the weights
// treat alike (matched or broadcast) merge, and a size-1 axis is dropped. The
// weights stride of a matched group is that of its last axis, of a broadcast
// group 0. Returns the number of groups, or -1 past `capacity`.
int groupAxes(const int64_t *x_shape, const int64_t *w_shape,
              const int64_t *wStride, int from, int to, int64_t *size,
              int64_t *stride, int capacity) {
  int n = 0;
  bool kind[kMrsMaxOuter + kMrsMaxInner];
  for (int d = from; d < to; ++d) {
    if (x_shape[d] == 1)
      continue;
    const bool same = w_shape[d] == x_shape[d];
    if (n > 0 && kind[n - 1] == same) {
      size[n - 1] *= x_shape[d];
      stride[n - 1] = same ? wStride[d] : 0;
      continue;
    }
    if (n == capacity)
      return -1;
    size[n] = x_shape[d];
    stride[n] = same ? wStride[d] : 0;
    kind[n++] = same;
  }
  return n;
}

} // namespace

extern "C" int hip_mul_reduce_sum(void *stream, void *output,
                                  void *count_output, const void *weights,
                                  int num_inputs, const void *const *x_ptrs,
                                  const int64_t *x_widths, int rank,
                                  const int64_t *x_shape,
                                  const int64_t *w_shape, int first_axis,
                                  int num_axes, int hip_dtype) {
  constexpr int kMaxRank = 16;
  if (hip_dtype != HIP_DTYPE_FLOAT16 && hip_dtype != HIP_DTYPE_FLOAT32)
    return -1;
  if (rank < 1 || rank > kMaxRank || num_axes < 1 ||
      first_axis + num_axes > rank || first_axis < 0 || num_inputs < 1 ||
      num_inputs > kMrsMaxInputs)
    return -1;
  const int a = first_axis, b = first_axis + num_axes;
  // Joined inputs are one row buffer each, so only the last axis can be what
  // they join along.
  if (num_inputs > 1 && !(num_axes == 1 && a == rank - 1))
    return -2;

  MrsShape sh;
  int64_t wStride[kMaxRank];
  wStride[rank - 1] = 1;
  for (int d = 0; d < rank; ++d) {
    if (x_shape[d] < 0 || w_shape[d] < 0)
      return -1;
    if (w_shape[d] != x_shape[d] && w_shape[d] != 1)
      return -1;
    sh.wElements *= w_shape[d];
    if (d >= a && d < b)
      sh.reduce *= x_shape[d];
    else if (d >= b)
      sh.inner *= x_shape[d];
    // The weights match x over the reduced axes.
    if (d >= a && d < b && w_shape[d] != x_shape[d] && x_shape[d] != 1)
      return -2;
  }
  for (int d = rank - 2; d >= 0; --d)
    wStride[d] = wStride[d + 1] * w_shape[d + 1];
  // The weights step of the reduced axis: their extent after the run.
  for (int d = b; d < rank; ++d)
    sh.wReduceStep *= w_shape[d];

  sh.numOuter = groupAxes(x_shape, w_shape, wStride, 0, a, sh.outerSize,
                          sh.outerWStride, kMrsMaxOuter);
  sh.numInner = groupAxes(x_shape, w_shape, wStride, b, rank, sh.innerSize,
                          sh.innerWStride, kMrsMaxInner);
  if (sh.numOuter < 0 || sh.numInner < 0)
    return -2;
  int64_t outerCount = 1;
  for (int k = 0; k < sh.numOuter; ++k)
    outerCount *= sh.outerSize[k];
  sh.numOut = outerCount * sh.inner;
  if (sh.numOut == 0 || sh.reduce == 0)
    return 0;

  // The joined row is R wide; each buffer must account for its share.
  int64_t widthSum = 0;
  for (int j = 0; j < num_inputs; ++j)
    widthSum += x_widths[j];
  if (num_inputs > 1 && widthSum != sh.reduce)
    return -1;
  int64_t single = sh.reduce;
  const int64_t *widths = x_widths;
  if (num_inputs == 1)
    widths = &single;

  hipStream_t hs = static_cast<hipStream_t>(stream);
  if (hip_dtype == HIP_DTYPE_FLOAT32)
    return dispatch<float>(hs, output, count_output, weights, num_inputs,
                           x_ptrs, widths, sh);
  return dispatch<__half>(hs, output, count_output, weights, num_inputs, x_ptrs,
                          widths, sh);
}
