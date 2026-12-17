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
// The host collapses the shapes to [outer groups (<= 4), R, I]: R is the
// product of the reduced dims and I of the dims after them. Each outer group
// is either matched or broadcast in `weights`, so its weights stride is the
// group's own or 0.
//  - I == 1: a thread sums a row of R products, with 16-byte loads when the
//    row, the pointers and every buffer width allow it;
//  - I > 1: consecutive threads own consecutive inner positions and step over
//    the reduced axis, so each of the R reads is coalesced.
// The product is rounded to the element type, as the separate Mul would write
// it, and summed in f32 in index order.

#include "debug_log.h"
#include "hip_custom_kernels.h"

#include <cstdint>
#include <cstdio>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

constexpr int kMrsMaxInputs = 16;
constexpr int kMrsMaxOuter = 4;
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
  IdxT inner;       // I
  IdxT wReduceStep; // weights stride of the reduced axis
  IdxT wInnerStep;  // weights stride of the inner position (0 or 1)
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

// I == 1: one thread per output, a row of R products.
template <typename T, typename IdxT, bool kVector>
__global__ void __launch_bounds__(kMrsBlock)
    mul_reduce_rows_kernel(T *__restrict__ out, const T *__restrict__ w,
                           MrsParams<IdxT> p) {
  constexpr int V = 16 / sizeof(T);
  const IdxT stride = static_cast<IdxT>(gridDim.x) * kMrsBlock;
  for (IdxT o = static_cast<IdxT>(blockIdx.x) * kMrsBlock + threadIdx.x;
       o < p.numOut; o += stride) {
    const T *wrow = w + mrsWeightsOffset(p, o);
    float acc = 0.0f;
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
          for (int i = 0; i < V; ++i)
            acc += mrsLoad(T(mrsProduct(xv.e[i], wv.e[i])));
        }
      } else {
        for (IdxT c = 0; c < width; ++c)
          acc += mrsLoad(T(mrsProduct(xrow[c], wj[c])));
      }
    }
    mrsStore(out + o, acc);
  }
}

// I > 1: consecutive threads own consecutive inner positions.
template <typename T, typename IdxT>
__global__ void __launch_bounds__(kMrsBlock)
    mul_reduce_strided_kernel(T *__restrict__ out, const T *__restrict__ w,
                              MrsParams<IdxT> p) {
  const T *x = static_cast<const T *>(p.xs[0]);
  const IdxT stride = static_cast<IdxT>(gridDim.x) * kMrsBlock;
  for (IdxT o = static_cast<IdxT>(blockIdx.x) * kMrsBlock + threadIdx.x;
       o < p.numOut; o += stride) {
    const IdxT outer = o / p.inner;
    const IdxT i = o - outer * p.inner;
    const T *xp = x + outer * p.reduce * p.inner + i;
    const T *wp = w + mrsWeightsOffset(p, outer) + i * p.wInnerStep;
    float acc = 0.0f;
    for (IdxT r = 0; r < p.reduce; ++r)
      acc += mrsLoad(T(mrsProduct(xp[r * p.inner], wp[r * p.wReduceStep])));
    mrsStore(out + o, acc);
  }
}

bool aligned16(const void *p) {
  return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

template <typename T, typename IdxT>
int launchMulReduceSum(hipStream_t stream, void *output, const void *weights,
                       MrsParams<IdxT> &p, bool vector) {
  int64_t blocks = (static_cast<int64_t>(p.numOut) + kMrsBlock - 1) / kMrsBlock;
  constexpr int64_t kMaxBlocks = int64_t{1} << 20;
  if (blocks > kMaxBlocks)
    blocks = kMaxBlocks;
  dim3 grid(static_cast<unsigned>(blocks)), block(kMrsBlock);
  T *out = static_cast<T *>(output);
  const T *w = static_cast<const T *>(weights);
  (void)hipGetLastError();
  if (p.inner > 1)
    hipLaunchKernelGGL((mul_reduce_strided_kernel<T, IdxT>), grid, block, 0,
                       stream, out, w, p);
  else if (vector)
    hipLaunchKernelGGL((mul_reduce_rows_kernel<T, IdxT, true>), grid, block, 0,
                       stream, out, w, p);
  else
    hipLaunchKernelGGL((mul_reduce_rows_kernel<T, IdxT, false>), grid, block, 0,
                       stream, out, w, p);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}

template <typename T>
int dispatch(hipStream_t stream, void *output, const void *weights,
             int numInputs, const void *const *xPtrs, const int64_t *widths,
             int numOuter, const int64_t *outerSize, const int64_t *outerWStride,
             int64_t reduce, int64_t inner, int64_t wReduceStep,
             int64_t wInnerStep, int64_t numOut, int64_t wElements) {
  // 32-bit indices when every x and weights offset, and the grid-stride step
  // past the last output, fit.
  const bool narrow = numOut * reduce <= INT32_MAX && wElements <= INT32_MAX &&
                      numOut + (int64_t{1} << 20) * kMrsBlock <= UINT32_MAX;
  constexpr int V = 16 / sizeof(T);
  bool vector = inner == 1 && reduce % V == 0 && aligned16(weights);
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
    p.numOut = numOut;
    p.numOuter = numOuter;
    for (int k = 0; k < numOuter; ++k) {
      p.outerSize[k] = outerSize[k];
      p.outerWStride[k] = outerWStride[k];
    }
    p.reduce = reduce;
    p.inner = inner;
    p.wReduceStep = wReduceStep;
    p.wInnerStep = wInnerStep;
  };
  if (narrow) {
    MrsParams<uint32_t> p{};
    fill(p);
    return launchMulReduceSum<T, uint32_t>(stream, output, weights, p, vector);
  }
  MrsParams<int64_t> p{};
  fill(p);
  return launchMulReduceSum<T, int64_t>(stream, output, weights, p, vector);
}

} // namespace

extern "C" int hip_mul_reduce_sum(void *stream, void *output,
                                  const void *weights, int num_inputs,
                                  const void *const *x_ptrs,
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

  int64_t reduce = 1, inner = 1, numOutOuter = 1, wElements = 1;
  for (int d = 0; d < rank; ++d) {
    if (x_shape[d] < 0 || w_shape[d] < 0)
      return -1;
    if (w_shape[d] != x_shape[d] && w_shape[d] != 1)
      return -1;
    wElements *= w_shape[d];
    if (d >= a && d < b)
      reduce *= x_shape[d];
    else if (d >= b)
      inner *= x_shape[d];
  }
  // The weights match x over the reduced axes and, over the axes after them,
  // either throughout or not at all.
  bool innerMatched = true, innerBroadcast = true;
  for (int d = 0; d < rank; ++d) {
    if (x_shape[d] == 1)
      continue;
    const bool same = w_shape[d] == x_shape[d];
    if (d >= a && d < b && !same)
      return -2;
    if (d >= b) {
      innerMatched &= same;
      innerBroadcast &= !same;
    }
  }
  if (!innerMatched && !innerBroadcast)
    return -2;
  const int64_t wReduceStep = innerMatched ? inner : 1;
  const int64_t wInnerStep = innerMatched ? 1 : 0;

  // Outer axes, size-1 axes dropped and neighbours of one kind merged.
  int numOuter = 0;
  int64_t outerSize[kMrsMaxOuter], outerWStride[kMrsMaxOuter];
  bool outerMatched[kMrsMaxOuter];
  int64_t wStride[kMaxRank];
  wStride[rank - 1] = 1;
  for (int d = rank - 2; d >= 0; --d)
    wStride[d] = wStride[d + 1] * w_shape[d + 1];
  for (int d = 0; d < a; ++d) {
    if (x_shape[d] == 1)
      continue;
    const bool same = w_shape[d] == x_shape[d];
    if (numOuter > 0 && outerMatched[numOuter - 1] == same) {
      outerSize[numOuter - 1] *= x_shape[d];
      outerWStride[numOuter - 1] = same ? wStride[d] : 0;
      continue;
    }
    if (numOuter == kMrsMaxOuter)
      return -2;
    outerSize[numOuter] = x_shape[d];
    outerWStride[numOuter] = same ? wStride[d] : 0;
    outerMatched[numOuter++] = same;
  }
  for (int k = 0; k < numOuter; ++k)
    numOutOuter *= outerSize[k];
  const int64_t numOut = numOutOuter * inner;
  if (numOut == 0 || reduce == 0)
    return 0;

  // The joined row is R wide; each buffer must account for its share.
  int64_t widthSum = 0;
  for (int j = 0; j < num_inputs; ++j)
    widthSum += x_widths[j];
  if (num_inputs > 1 && widthSum != reduce)
    return -1;
  int64_t single = reduce;
  const int64_t *widths = x_widths;
  if (num_inputs == 1)
    widths = &single;

  hipStream_t hs = static_cast<hipStream_t>(stream);
  if (hip_dtype == HIP_DTYPE_FLOAT32)
    return dispatch<float>(hs, output, weights, num_inputs, x_ptrs, widths,
                           numOuter, outerSize, outerWStride, reduce, inner,
                           wReduceStep, wInnerStep, numOut, wElements);
  return dispatch<__half>(hs, output, weights, num_inputs, x_ptrs, widths,
                          numOuter, outerSize, outerWStride, reduce, inner,
                          wReduceStep, wInnerStep, numOut, wElements);
}
