/*
 * Copyright (C) 2023 - 2025 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip_custom_kernels.h"
#include "debug_log.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

// =============================================================================
// INT64 reductions
// =============================================================================

// Parallel sum reduction for i64. Each block reduces one output element
// using shared memory.
//
// `inner` is the product of the input dims AFTER the reduced axis (1 for a
// trailing/contiguous reduce). For the output element at linear index
// `out_idx`, decompose it into outer/inner indices:
//   oo = out_idx / inner   (outer: index of the block of `inner` outputs)
//   ii = out_idx % inner   (inner: offset within that block)
// The `reduce_size` reduced elements then live at
//   data[oo*reduce_size*inner + r*inner + ii]   for r in [0, reduce_size)
// i.e. strided by `inner`. inner==1 collapses to the original contiguous slice
//   data[out_idx*reduce_size + r].
// Example (NCHW channel reduce [1,512,64,64] -> [1,1,64,64]): inner = 64*64 =
// 4096, reduce_size = 512; out_idx=100 -> oo=0, ii=100, reads
// data[r*4096 + 100] for r in [0,512).
__global__ void reduce_sum_i64_kernel(
    const int64_t* __restrict__ data,
    int64_t* __restrict__ output,
    int64_t reduce_size,
    int64_t inner,
    int64_t num_output_elements) {
  extern __shared__ int64_t sdata[];

  int64_t out_idx = blockIdx.x;
  if (out_idx >= num_output_elements) return;

  int64_t oo = out_idx / inner;
  int64_t ii = out_idx - oo * inner;
  const int64_t* slice = data + oo * reduce_size * inner + ii;
  int tid = threadIdx.x;

  // Each thread accumulates a partial sum over its strided portion
  int64_t sum = 0;
  for (int64_t i = tid; i < reduce_size; i += blockDim.x) {
    sum += slice[i * inner];
  }
  sdata[tid] = sum;
  __syncthreads();

  // Tree reduction in shared memory
  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (static_cast<unsigned int>(tid) < s) {
      sdata[tid] += sdata[tid + s];
    }
    __syncthreads();
  }

  if (tid == 0) {
    output[out_idx] = sdata[0];
  }
}

// Parallel sum reduction for i64. Each block reduces one output element
// by summing reduce_size consecutive input elements using warp shuffles and
// a small shared-memory staging area for cross-warp reduction.
__device__ inline int64_t warp_reduce_sum_i64(int64_t value) {
  const unsigned long long mask = __activemask();
  for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
    value += __shfl_down_sync(mask, value, offset);
  }
  return value;
}

__global__ void reduce_sum_i64_shfl_kernel(
    const int64_t* __restrict__ data,
    int64_t* __restrict__ output,
    int64_t reduce_size,
    int64_t inner,
    int64_t num_output_elements) {
  extern __shared__ int64_t sdata[];

  int64_t out_idx = blockIdx.x;
  if (out_idx >= num_output_elements) return;

  int64_t oo = out_idx / inner;
  int64_t ii = out_idx - oo * inner;
  const int64_t* slice = data + oo * reduce_size * inner + ii;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid % warpSize;
  const int warp_id = tid / warpSize;
  const int num_warps = (static_cast<int>(blockDim.x) + warpSize - 1) / warpSize;
  const int64_t stride = static_cast<int64_t>(blockDim.x);

  // Each thread accumulates a partial sum over its strided portion. When the
  // reduce axis is contiguous (inner==1) and the slice is 16-byte aligned we
  // read two i64 values at a time; otherwise (non-contiguous axis, inner>1, or
  // misaligned) we fall back to an unrolled scalar loop with `inner` stride.
  int64_t sum = 0;
  const bool use_vectorized =
      (inner == 1) &&
      (reinterpret_cast<std::uintptr_t>(slice) & (alignof(longlong2) - 1)) == 0;

  if (use_vectorized) {
    const int64_t vec_size = reduce_size / 2;
    const int64_t vec_stride = stride;
    const longlong2* slice_vec = reinterpret_cast<const longlong2*>(slice);

    int64_t vec_idx = tid;
    for (; vec_idx + vec_stride < vec_size; vec_idx += vec_stride * 2) {
      const longlong2 v0 = slice_vec[vec_idx];
      const longlong2 v1 = slice_vec[vec_idx + vec_stride];
      sum += static_cast<int64_t>(v0.x) + static_cast<int64_t>(v0.y);
      sum += static_cast<int64_t>(v1.x) + static_cast<int64_t>(v1.y);
    }
    for (; vec_idx < vec_size; vec_idx += vec_stride) {
      const longlong2 v = slice_vec[vec_idx];
      sum += static_cast<int64_t>(v.x) + static_cast<int64_t>(v.y);
    }

    if (((reduce_size & 1) != 0) && tid == 0) {
      sum += slice[reduce_size - 1];
    }
  } else {
    int64_t i = tid;
    for (; i + stride < reduce_size; i += stride * 2) {
      sum += slice[i * inner];
      sum += slice[(i + stride) * inner];
    }
    for (; i < reduce_size; i += stride) {
      sum += slice[i * inner];
    }
  }

  sum = warp_reduce_sum_i64(sum);

  if (lane == 0) {
    sdata[warp_id] = sum;
  }
  __syncthreads();

  if (warp_id == 0) {
    int64_t block_sum = lane < num_warps ? sdata[lane] : 0;
    block_sum = warp_reduce_sum_i64(block_sum);

    if (tid == 0) {
      output[out_idx] = block_sum;
    }
  }
}

// =============================================================================
// INT32 reduction
// =============================================================================

// Parallel sum reduction for i32. Accumulates in int64 to avoid overflow when
// reducing large slices, then narrows to int32 for the final write. Matches
// ONNX ReduceSum semantics where the output type equals the input type but
// intermediate accumulation should not silently wrap.
__global__ void reduce_sum_i32_kernel(
    const int32_t* __restrict__ data,
    int32_t* __restrict__ output,
    int64_t reduce_size,
    int64_t inner,
    int64_t num_output_elements) {
  extern __shared__ int64_t sdata_i32[];

  int64_t out_idx = blockIdx.x;
  if (out_idx >= num_output_elements) return;

  int64_t oo = out_idx / inner;
  int64_t ii = out_idx - oo * inner;
  const int32_t* slice = data + oo * reduce_size * inner + ii;
  int tid = threadIdx.x;

  int64_t sum = 0;
  for (int64_t i = tid; i < reduce_size; i += blockDim.x) {
    sum += static_cast<int64_t>(slice[i * inner]);
  }
  sdata_i32[tid] = sum;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (static_cast<unsigned int>(tid) < s) {
      sdata_i32[tid] += sdata_i32[tid + s];
    }
    __syncthreads();
  }

  if (tid == 0) {
    output[out_idx] = static_cast<int32_t>(sdata_i32[0]);
  }
}

// =============================================================================
// FP16 reduction
// =============================================================================

// Parallel sum reduction for fp16. Accumulates in float to avoid the precision
// loss / overflow that would occur with a half accumulator over long slices,
// then narrows back to half for the final write. This mirrors how cuDNN/MIOpen
// implement fp16 reductions.
__global__ void reduce_sum_f16_kernel(
    const __half* __restrict__ data,
    __half* __restrict__ output,
    int64_t reduce_size,
    int64_t inner,
    int64_t num_output_elements) {
  extern __shared__ float sdata_f16[];

  int64_t out_idx = blockIdx.x;
  if (out_idx >= num_output_elements) return;

  int64_t oo = out_idx / inner;
  int64_t ii = out_idx - oo * inner;
  const __half* slice = data + oo * reduce_size * inner + ii;
  int tid = threadIdx.x;

  float sum = 0.0f;
  for (int64_t i = tid; i < reduce_size; i += blockDim.x) {
    sum += __half2float(slice[i * inner]);
  }
  sdata_f16[tid] = sum;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (static_cast<unsigned int>(tid) < s) {
      sdata_f16[tid] += sdata_f16[tid + s];
    }
    __syncthreads();
  }

  if (tid == 0) {
    output[out_idx] = __float2half(sdata_f16[0]);
  }
}

// =============================================================================
// FP32 reduction
// =============================================================================

// Parallel sum reduction for fp32. Some models upcast to fp32 before a sum for
// numerical stability (e.g. a fp32 softmax-denominator / RMSNorm chain exported
// as Cast(fp16->fp32) -> ... -> ReduceSum), so ReduceSum must accept fp32 as
// well as fp16. Accumulator and storage are both float; structure is otherwise
// identical to the fp16 kernel.
__global__ void reduce_sum_f32_kernel(
    const float* __restrict__ data,
    float* __restrict__ output,
    int64_t reduce_size,
    int64_t inner,
    int64_t num_output_elements) {
  extern __shared__ float sdata_f32[];

  int64_t out_idx = blockIdx.x;
  if (out_idx >= num_output_elements) return;

  int64_t oo = out_idx / inner;
  int64_t ii = out_idx - oo * inner;
  const float* slice = data + oo * reduce_size * inner + ii;
  int tid = threadIdx.x;

  float sum = 0.0f;
  for (int64_t i = tid; i < reduce_size; i += blockDim.x) {
    sum += slice[i * inner];
  }
  sdata_f32[tid] = sum;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (static_cast<unsigned int>(tid) < s) {
      sdata_f32[tid] += sdata_f32[tid + s];
    }
    __syncthreads();
  }

  if (tid == 0) {
    output[out_idx] = sdata_f32[0];
  }
}

// =============================================================================
// Host launcher
// =============================================================================

extern "C" int hip_reduce_sum(
    void* stream,
    const void* data,
    void* output,
    int64_t num_input_elements,
    int64_t num_output_elements,
    int64_t inner_size,
    int hip_dtype) {
  if (num_output_elements <= 0) return 0;
  if (inner_size <= 0) inner_size = 1;

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);

  if (num_input_elements % num_output_elements != 0) {
    fprintf(stderr,
            "[custom_kernels] hip_reduce_sum: input(%lld) not divisible "
            "by output(%lld)\n",
            (long long)num_input_elements, (long long)num_output_elements);
    return -1;
  }

  int64_t reduce_size = num_input_elements / num_output_elements;

  // Block size derivation shared by all dtype branches: cap at 256, then round
  // down to the next power of two when reduce_size is small so the in-kernel
  // tree reduction has a power-of-two range.
  auto pick_block_size = [reduce_size]() {
    int block_size = 256;
    if (reduce_size < 256) {
      block_size = 1;
      while (block_size < reduce_size) block_size <<= 1;
      if (block_size < 1) block_size = 1;
    }
    return block_size;
  };

  switch (hip_dtype) {
    case HIP_DTYPE_INT64: {
      int block_size = pick_block_size();
      size_t shared_mem = block_size * sizeof(int64_t);

      CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_reduce_sum: dtype=INT64, "
              "input=%lld, output=%lld, reduce_size=%lld, "
              "grid=%lld, block=%d, smem=%zu\n",
              (long long)num_input_elements, (long long)num_output_elements,
              (long long)reduce_size, (long long)num_output_elements,
              block_size, shared_mem);

      // Use the warp-shuffle kernel only for large contiguous reductions; the
      // vectorized shfl path is only valid for a contiguous reduce (inner==1).
      constexpr int64_t kReduceShflThreshold = 2048;
      if(reduce_size >= kReduceShflThreshold && inner_size == 1){
        hipLaunchKernelGGL(reduce_sum_i64_shfl_kernel,
                         dim3(static_cast<unsigned>(num_output_elements)),
                         dim3(block_size),
                         shared_mem, hip_stream,
                         static_cast<const int64_t*>(data),
                         static_cast<int64_t*>(output),
                         reduce_size, inner_size, num_output_elements);
      }
      else{
        hipLaunchKernelGGL(reduce_sum_i64_kernel,
                         dim3(static_cast<unsigned>(num_output_elements)),
                         dim3(block_size),
                         shared_mem, hip_stream,
                         static_cast<const int64_t*>(data),
                         static_cast<int64_t*>(output),
                         reduce_size, inner_size, num_output_elements);
      }
      break;
    }
    case HIP_DTYPE_INT32: {
      int block_size = pick_block_size();
      // Shared mem holds int64 accumulators (one per thread) for overflow-safe
      // accumulation; output is narrowed to int32 by the kernel.
      size_t shared_mem = block_size * sizeof(int64_t);

      CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_reduce_sum: dtype=INT32, "
              "input=%lld, output=%lld, reduce_size=%lld, "
              "grid=%lld, block=%d, smem=%zu\n",
              (long long)num_input_elements, (long long)num_output_elements,
              (long long)reduce_size, (long long)num_output_elements,
              block_size, shared_mem);

      hipLaunchKernelGGL(reduce_sum_i32_kernel,
                       dim3(static_cast<unsigned>(num_output_elements)),
                       dim3(block_size),
                       shared_mem, hip_stream,
                       static_cast<const int32_t*>(data),
                       static_cast<int32_t*>(output),
                       reduce_size, inner_size, num_output_elements);
      break;
    }
    case HIP_DTYPE_FLOAT16: {
      int block_size = pick_block_size();
      // Shared mem holds float accumulators (one per thread) to avoid fp16
      // precision loss; output is narrowed to half by the kernel.
      size_t shared_mem = block_size * sizeof(float);

      CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_reduce_sum: dtype=FLOAT16, "
              "input=%lld, output=%lld, reduce_size=%lld, "
              "grid=%lld, block=%d, smem=%zu\n",
              (long long)num_input_elements, (long long)num_output_elements,
              (long long)reduce_size, (long long)num_output_elements,
              block_size, shared_mem);

      hipLaunchKernelGGL(reduce_sum_f16_kernel,
                       dim3(static_cast<unsigned>(num_output_elements)),
                       dim3(block_size),
                       shared_mem, hip_stream,
                       static_cast<const __half*>(data),
                       static_cast<__half*>(output),
                       reduce_size, inner_size, num_output_elements);
      break;
    }
    case HIP_DTYPE_FLOAT32: {
      int block_size = pick_block_size();
      size_t shared_mem = block_size * sizeof(float);

      CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_reduce_sum: dtype=FLOAT32, "
              "input=%lld, output=%lld, reduce_size=%lld, "
              "grid=%lld, block=%d, smem=%zu\n",
              (long long)num_input_elements, (long long)num_output_elements,
              (long long)reduce_size, (long long)num_output_elements,
              block_size, shared_mem);

      hipLaunchKernelGGL(reduce_sum_f32_kernel,
                       dim3(static_cast<unsigned>(num_output_elements)),
                       dim3(block_size),
                       shared_mem, hip_stream,
                       static_cast<const float*>(data),
                       static_cast<float*>(output),
                       reduce_size, inner_size, num_output_elements);
      break;
    }
    default:
      fprintf(stderr,
              "[custom_kernels] hip_reduce_sum: unsupported dtype=%d\n",
              hip_dtype);
      return -1;
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_reduce_sum launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

// =============================================================================
// FP16 / FP32 mean reduction
// =============================================================================
//
// ONNX ReduceMean is float-domain: both dtypes accumulate in float and divide by
// reduce_size = num_input / num_output before narrowing. Keeping the division
// in-kernel (rather than synthesizing a 1/reduce_size scalar constant and a
// separate Mul) is what makes hip.reduce_mean tolerant of a dynamic reduce axis:
// reduce_size is computed at runtime, never baked into the IR. fp32 inputs come
// from models that upcast to fp32 before the mean (e.g. an RMSNorm computed in
// fp32 for stability).
//
// One block per output element is a poor fit for the shapes that occur in
// practice, so the host launcher picks one of three kernels from the shape:
//
//  * strided (inner > 1): a channel-axis reduce such as an RMSNorm over C of an
//    NCHW tensor. Adjacent threads own adjacent output columns, so every load
//    is a contiguous (and, when aligned, 16-byte vector) read; threadIdx.y
//    splits the reduced axis and the partial sums meet in shared memory. Mapping
//    a block to one output instead makes adjacent threads read `inner` elements
//    apart, which wastes almost all of each cache line.
//  * rows (inner == 1, long rows): one block per row, 16-byte loads and a warp
//    shuffle reduction. When there are few rows the reduce axis is also split
//    across blocks (the partial sums go through a caller-provided scratch buffer
//    and a second tiny kernel) so the GPU is not left mostly idle.
//  * small (inner == 1, short rows): one thread per output. A block per row
//    would be a 2-32 thread workgroup, i.e. mostly empty wavefronts.

template <typename T> struct MeanElem;
template <> struct MeanElem<__half> {
  static __device__ __forceinline__ float load(__half v) {
    return __half2float(v);
  }
  static __device__ __forceinline__ __half store(float v) {
    return __float2half(v);
  }
};
template <> struct MeanElem<float> {
  static __device__ __forceinline__ float load(float v) { return v; }
  static __device__ __forceinline__ float store(float v) { return v; }
};

// Unsigned integer type of the requested byte width, used to issue a single
// 2/4/8/16-byte load for VEC consecutive elements.
template <int BYTES> struct MeanRaw;
template <> struct MeanRaw<2> { using type = unsigned short; };
template <> struct MeanRaw<4> { using type = unsigned int; };
template <> struct MeanRaw<8> { using type = uint2; };
template <> struct MeanRaw<16> { using type = uint4; };

// Loads VEC consecutive elements with one access. `p` must be aligned to
// sizeof(T) * VEC; the host launcher only selects VEC > 1 when it is.
template <typename T, int VEC>
__device__ __forceinline__ void mean_load_vec(const T* p, float (&out)[VEC]) {
  using Raw = typename MeanRaw<static_cast<int>(sizeof(T)) * VEC>::type;
  const Raw raw = *reinterpret_cast<const Raw*>(p);
  T tmp[VEC];
  __builtin_memcpy(tmp, &raw, sizeof(raw));
#pragma unroll
  for (int v = 0; v < VEC; ++v)
    out[v] = MeanElem<T>::load(tmp[v]);
}

// Strided reduce: x is [outer, R, inner], y is [outer, inner]. Block
// (blockIdx.x) covers TX * VEC consecutive columns of one outer slice, with
// blockDim = (TX, RS); `colBlocks` blocks make up one outer slice.
template <typename T, int VEC>
__global__ void reduce_mean_strided_kernel(const T* __restrict__ x,
                                           T* __restrict__ y, int64_t R,
                                           int64_t inner, int colBlocks) {
  extern __shared__ float mean_part[];
  const int TX = blockDim.x;
  const int RS = blockDim.y;
  const int64_t oo = blockIdx.x / colBlocks;
  const int64_t cb = blockIdx.x - oo * colBlocks;
  const int64_t col = (cb * TX + threadIdx.x) * VEC;

  float acc[VEC];
#pragma unroll
  for (int v = 0; v < VEC; ++v)
    acc[v] = 0.f;
  if (col < inner) {
    const T* base = x + oo * R * inner + col;
    for (int64_t r = threadIdx.y; r < R; r += RS) {
      float f[VEC];
      mean_load_vec<T, VEC>(base + r * inner, f);
#pragma unroll
      for (int v = 0; v < VEC; ++v)
        acc[v] += f[v];
    }
  }

  const float denom = static_cast<float>(R);
  if (RS == 1) {
    if (col < inner) {
#pragma unroll
      for (int v = 0; v < VEC; ++v)
        y[oo * inner + col + v] = MeanElem<T>::store(acc[v] / denom);
    }
    return;
  }

  // Layout [RS][TX * VEC]: lane-contiguous, so there are no bank conflicts.
#pragma unroll
  for (int v = 0; v < VEC; ++v)
    mean_part[threadIdx.y * (TX * VEC) + threadIdx.x * VEC + v] = acc[v];
  __syncthreads();
  if (threadIdx.y == 0 && col < inner) {
#pragma unroll
    for (int v = 0; v < VEC; ++v) {
      float s = 0.f;
      for (int k = 0; k < RS; ++k)
        s += mean_part[k * (TX * VEC) + threadIdx.x * VEC + v];
      y[oo * inner + col + v] = MeanElem<T>::store(s / denom);
    }
  }
}

// Block-wide sum via warp shuffles; the result is valid in thread 0. `lds`
// must hold one float per warp (at most 32 for a 1024-thread block).
__device__ __forceinline__ float mean_block_sum(float v, float* lds) {
  for (int off = warpSize / 2; off > 0; off >>= 1)
    v += __shfl_down(v, off);
  const int lane = threadIdx.x % warpSize;
  const int wid = threadIdx.x / warpSize;
  if (lane == 0)
    lds[wid] = v;
  __syncthreads();
  const int nw = (blockDim.x + warpSize - 1) / warpSize;
  v = (threadIdx.x < nw) ? lds[threadIdx.x] : 0.f;
  if (wid == 0) {
    for (int off = warpSize / 2; off > 0; off >>= 1)
      v += __shfl_down(v, off);
  }
  return v;
}

// Rows reduce: x is [outer, R]. Block (row = blockIdx.x, chunk = blockIdx.y)
// sums elements [chunk * chunkLen, min(R, (chunk + 1) * chunkLen)) of its row.
// With one chunk per row the mean is written directly; otherwise the fp32
// partial sum goes to `partial[row * chunks + chunk]` for the final kernel.
// `chunkLen` is a multiple of VEC.
template <typename T, int VEC>
__global__ void reduce_mean_rows_kernel(const T* __restrict__ x,
                                        T* __restrict__ y,
                                        float* __restrict__ partial, int64_t R,
                                        int64_t chunkLen, int chunks) {
  __shared__ float lds[32];
  const int64_t row = blockIdx.x;
  const int64_t begin = static_cast<int64_t>(blockIdx.y) * chunkLen;
  const int64_t end = begin + chunkLen < R ? begin + chunkLen : R;
  const T* p = x + row * R;

  float s = 0.f;
  int64_t i = begin + static_cast<int64_t>(threadIdx.x) * VEC;
  for (; i + VEC <= end; i += static_cast<int64_t>(blockDim.x) * VEC) {
    float f[VEC];
    mean_load_vec<T, VEC>(p + i, f);
#pragma unroll
    for (int v = 0; v < VEC; ++v)
      s += f[v];
  }
  // Elements after the last whole vector of the chunk.
  const int64_t tail = begin + ((end - begin) / VEC) * VEC;
  for (int64_t k = tail + threadIdx.x; k < end; k += blockDim.x)
    s += MeanElem<T>::load(p[k]);

  s = mean_block_sum(s, lds);
  if (threadIdx.x == 0) {
    if (chunks == 1)
      y[row] = MeanElem<T>::store(s / static_cast<float>(R));
    else
      partial[row * chunks + blockIdx.y] = s;
  }
}

// Combines the per-chunk partial sums of one row (block) into the mean.
template <typename T>
__global__ void reduce_mean_rows_final_kernel(const float* __restrict__ partial,
                                              T* __restrict__ y, int64_t R,
                                              int chunks) {
  __shared__ float lds[32];
  float s = 0.f;
  for (int i = threadIdx.x; i < chunks; i += blockDim.x)
    s += partial[static_cast<int64_t>(blockIdx.x) * chunks + i];
  s = mean_block_sum(s, lds);
  if (threadIdx.x == 0)
    y[blockIdx.x] = MeanElem<T>::store(s / static_cast<float>(R));
}

// Short contiguous rows: one thread per output element.
template <typename T>
__global__ void reduce_mean_small_kernel(const T* __restrict__ x,
                                         T* __restrict__ y, int64_t R,
                                         int64_t num_output_elements) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_output_elements)
    return;
  const T* p = x + idx * R;
  float s = 0.f;
  for (int64_t r = 0; r < R; ++r)
    s += MeanElem<T>::load(p[r]);
  y[idx] = MeanElem<T>::store(s / static_cast<float>(R));
}

namespace {

constexpr int64_t kMeanSmallRows = 32;
// Rows reduce: split a row across blocks only when there are fewer rows than
// this, into at most kMeanTargetBlocks blocks overall and chunks of at least
// kMeanMinChunk elements (smaller chunks do not amortize the second pass).
constexpr int64_t kMeanSplitMaxRows = 256;
constexpr int64_t kMeanTargetBlocks = 512;
constexpr int64_t kMeanMinChunk = 4096;

int mean_pow2_floor(int64_t v) {
  int p = 1;
  while ((static_cast<int64_t>(p) << 1) <= v)
    p <<= 1;
  return p;
}

int mean_pow2_ceil(int64_t v) {
  int p = 1;
  while (p < v)
    p <<= 1;
  return p;
}

// Number of blocks a row is split into, before rounding the chunk length up to
// a vector multiple (which can only lower it).
int64_t mean_planned_chunks(int64_t outer, int64_t R) {
  if (outer >= kMeanSplitMaxRows || R < 2 * kMeanMinChunk)
    return 1;
  const int64_t chunks =
      std::min((kMeanTargetBlocks + outer - 1) / outer, R / kMeanMinChunk);
  return std::max<int64_t>(chunks, 1);
}

// Widest vector (in elements, at most 16 bytes) such that `ok(vec)` holds.
template <typename Pred> int mean_pick_vec(int max_vec, Pred ok) {
  int vec = max_vec;
  while (vec > 1 && !ok(vec))
    vec >>= 1;
  return vec;
}

template <typename T, int VEC>
int launch_mean_strided(hipStream_t stream, const T* x, T* y, int64_t outer,
                        int64_t R, int64_t inner) {
  // One block spans TX lanes of VEC columns each; narrow inner dims use fewer
  // lanes rather than leaving most of the block idle.
  const int64_t lanes = (inner + VEC - 1) / VEC;
  const int tx = static_cast<int>(std::min<int64_t>(64, mean_pow2_ceil(lanes)));
  const int64_t col_blocks = (lanes + tx - 1) / tx;
  const int64_t blocks = col_blocks * outer;

  // Rows of R per block. Start at ~256 threads per block, then widen while the
  // grid is too small to fill the GPU, keeping at least 4 rows per thread and
  // the shared-memory staging buffer within 32 KiB.
  const int max_threads_y = std::max(1, 1024 / tx);
  const int max_lds_y =
      std::max<int>(1, static_cast<int>(32768 / (tx * VEC * sizeof(float))));
  const int max_ry = std::min({max_threads_y, max_lds_y,
                               mean_pow2_floor(std::max<int64_t>(R, 1))});
  int ry = std::min(max_ry, mean_pow2_floor(std::max(1, 256 / tx)));
  while (blocks * ry < kMeanTargetBlocks && ry * 2 <= max_ry &&
         R / (ry * 2) >= 4)
    ry *= 2;

  if (blocks > 0x7fffffffLL)
    return -1;
  const size_t shared =
      ry > 1 ? static_cast<size_t>(ry) * tx * VEC * sizeof(float) : 0;
  CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_reduce_mean: strided vec=%d "
                           "tx=%d ry=%d blocks=%lld\n",
                           VEC, tx, ry, (long long)blocks);
  hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_mean_strided_kernel<T, VEC>),
                     dim3(static_cast<unsigned>(blocks)), dim3(tx, ry), shared,
                     stream, x, y, R, inner, static_cast<int>(col_blocks));
  return 0;
}

template <typename T>
int dispatch_mean_strided(hipStream_t stream, const T* x, T* y, int64_t outer,
                          int64_t R, int64_t inner) {
  constexpr int kMaxVec = 16 / sizeof(T);
  const auto addr = reinterpret_cast<std::uintptr_t>(x);
  // Widest aligned vector that still leaves a full row of 64 lanes across the
  // columns; narrower inner dims fall back to vec == 1 and fewer lanes.
  const int v = mean_pick_vec(kMaxVec, [&](int vv) {
    return inner % vv == 0 && addr % (vv * sizeof(T)) == 0 &&
           inner / vv >= 64;
  });
  switch (v) {
  case 8:
    if constexpr (kMaxVec >= 8)
      return launch_mean_strided<T, 8>(stream, x, y, outer, R, inner);
    [[fallthrough]];
  case 4:
    if constexpr (kMaxVec >= 4)
      return launch_mean_strided<T, 4>(stream, x, y, outer, R, inner);
    [[fallthrough]];
  case 2:
    return launch_mean_strided<T, 2>(stream, x, y, outer, R, inner);
  default:
    return launch_mean_strided<T, 1>(stream, x, y, outer, R, inner);
  }
}

template <typename T, int VEC>
int launch_mean_rows(hipStream_t stream, const T* x, T* y, float* scratch,
                     size_t scratch_bytes, int64_t outer, int64_t R) {
  int64_t chunks = mean_planned_chunks(outer, R);
  int64_t chunk_len = R;
  if (chunks > 1) {
    chunk_len = ((R + chunks - 1) / chunks + VEC - 1) / VEC * VEC;
    chunks = (R + chunk_len - 1) / chunk_len;
  }
  // Without room for the partial sums, fall back to one block per row.
  if (chunks > 1 &&
      (scratch == nullptr ||
       scratch_bytes < static_cast<size_t>(outer * chunks) * sizeof(float))) {
    chunks = 1;
    chunk_len = R;
  }
  const int block =
      chunks > 1 ? 256
                 : std::max(32, std::min<int>(256, mean_pow2_ceil((R + VEC - 1) /
                                                                  VEC)));
  CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_reduce_mean: rows vec=%d "
                           "block=%d chunks=%lld outer=%lld\n",
                           VEC, block, (long long)chunks, (long long)outer);
  if (outer > 0x7fffffffLL)
    return -1;
  hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_mean_rows_kernel<T, VEC>),
                     dim3(static_cast<unsigned>(outer),
                          static_cast<unsigned>(chunks)),
                     dim3(block), 0, stream, x, y, scratch, R, chunk_len,
                     static_cast<int>(chunks));
  if (chunks > 1) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_mean_rows_final_kernel<T>),
                       dim3(static_cast<unsigned>(outer)), dim3(64), 0, stream,
                       scratch, y, R, static_cast<int>(chunks));
  }
  return 0;
}

template <typename T>
int dispatch_mean_rows(hipStream_t stream, const T* x, T* y, float* scratch,
                       size_t scratch_bytes, int64_t outer, int64_t R) {
  constexpr int kMaxVec = 16 / sizeof(T);
  const auto addr = reinterpret_cast<std::uintptr_t>(x);
  // Rows are R elements apart, so every row start is vector aligned iff the
  // base is and R is a multiple of the vector width.
  const int v = mean_pick_vec(kMaxVec, [&](int vv) {
    return R % vv == 0 && addr % (vv * sizeof(T)) == 0;
  });
  switch (v) {
  case 8:
    if constexpr (kMaxVec >= 8)
      return launch_mean_rows<T, 8>(
          stream, x, y, scratch, scratch_bytes, outer, R);
    [[fallthrough]];
  case 4:
    if constexpr (kMaxVec >= 4)
      return launch_mean_rows<T, 4>(
          stream, x, y, scratch, scratch_bytes, outer, R);
    [[fallthrough]];
  case 2:
    return launch_mean_rows<T, 2>(stream, x, y, scratch, scratch_bytes, outer,
                                  R);
  default:
    return launch_mean_rows<T, 1>(stream, x, y, scratch, scratch_bytes, outer,
                                  R);
  }
}

template <typename T>
int launch_mean(hipStream_t stream, const void* data, void* output,
                int64_t outer, int64_t R, int64_t inner, void* scratch,
                size_t scratch_bytes) {
  const T* x = static_cast<const T*>(data);
  T* y = static_cast<T*>(output);
  if (inner > 1)
    return dispatch_mean_strided<T>(stream, x, y, outer, R, inner);
  if (R <= kMeanSmallRows) {
    const int64_t n = outer;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_mean_small_kernel<T>),
                       dim3(static_cast<unsigned>((n + 255) / 256)), dim3(256),
                       0, stream, x, y, R, n);
    return 0;
  }
  return dispatch_mean_rows<T>(stream, x, y, static_cast<float*>(scratch),
                               scratch_bytes, outer, R);
}

} // namespace

// Bytes of scratch hip_reduce_mean can use for this shape (0 if none). Pass at
// least this much to get the split-row path; a smaller or null scratch is safe
// and just selects one block per row.
extern "C" size_t hip_reduce_mean_scratch_bytes(int64_t num_input_elements,
                                                int64_t num_output_elements,
                                                int64_t inner_size) {
  if (num_output_elements <= 0 || num_input_elements % num_output_elements != 0)
    return 0;
  if (inner_size <= 0)
    inner_size = 1;
  const int64_t R = num_input_elements / num_output_elements;
  if (inner_size != 1 || R <= kMeanSmallRows)
    return 0;
  const int64_t chunks = mean_planned_chunks(num_output_elements, R);
  return chunks > 1
             ? static_cast<size_t>(num_output_elements * chunks) * sizeof(float)
             : 0;
}

extern "C" int hip_reduce_mean(
    void* stream,
    const void* data,
    void* output,
    int64_t num_input_elements,
    int64_t num_output_elements,
    int64_t inner_size,
    int hip_dtype,
    void* scratch,
    size_t scratch_bytes) {
  if (num_output_elements <= 0) return 0;
  if (inner_size <= 0) inner_size = 1;

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);

  if (num_input_elements % num_output_elements != 0 ||
      num_output_elements % inner_size != 0) {
    fprintf(stderr,
            "[custom_kernels] hip_reduce_mean: input(%lld) / output(%lld) / "
            "inner(%lld) are inconsistent\n",
            (long long)num_input_elements, (long long)num_output_elements,
            (long long)inner_size);
    return -1;
  }

  const int64_t reduce_size = num_input_elements / num_output_elements;
  const int64_t outer = num_output_elements / inner_size;

  // ONNX ReduceMean is float-domain. fp16 is the common true-fp16 EP path; fp32
  // is required by models that upcast to fp32 before the mean (e.g. an attention
  // QK-normalization RMSNorm computed in fp32 for stability). Integer dtypes are
  // rejected so a genuine regression surfaces loudly rather than mis-dividing.
  if (hip_dtype != HIP_DTYPE_FLOAT16 && hip_dtype != HIP_DTYPE_FLOAT32) {
    fprintf(stderr,
            "[custom_kernels] hip_reduce_mean: unsupported dtype=%d "
            "(only FLOAT16/FLOAT32)\n",
            hip_dtype);
    return -1;
  }

  CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_reduce_mean: dtype=%s, "
          "input=%lld, output=%lld, reduce_size=%lld, inner=%lld\n",
          hip_dtype == HIP_DTYPE_FLOAT16 ? "FLOAT16" : "FLOAT32",
          (long long)num_input_elements, (long long)num_output_elements,
          (long long)reduce_size, (long long)inner_size);

  // Clear any stale error so the check after the launch reports this launch.
  (void)hipGetLastError();
  int rc = hip_dtype == HIP_DTYPE_FLOAT16
               ? launch_mean<__half>(hip_stream, data, output, outer,
                                     reduce_size, inner_size, scratch,
                                     scratch_bytes)
               : launch_mean<float>(hip_stream, data, output, outer,
                                    reduce_size, inner_size, scratch,
                                    scratch_bytes);
  if (rc != 0) {
    fprintf(stderr,
            "[custom_kernels] hip_reduce_mean: launch grid too large\n");
    return rc;
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_reduce_mean launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

// =============================================================================
// FP16 / FP32 L2 norm reduction (ReduceL2)
// =============================================================================
//
// Identical structure to reduce_mean_* but accumulates sum(x^2) and writes
// sqrt(sum) instead of mean.
__global__ void reduce_l2_f16_kernel(
    const __half* __restrict__ data,
    __half* __restrict__ output,
    int64_t reduce_size,
    int64_t inner,
    int64_t num_output_elements) {
  extern __shared__ float sdata_l2_f16[];

  int64_t out_idx = blockIdx.x;
  if (out_idx >= num_output_elements) return;

  int64_t oo = out_idx / inner;
  int64_t ii = out_idx - oo * inner;
  const __half* slice = data + oo * reduce_size * inner + ii;
  int tid = threadIdx.x;

  float sum_sq = 0.0f;
  for (int64_t i = tid; i < reduce_size; i += blockDim.x) {
    float val = __half2float(slice[i * inner]);
    sum_sq += val * val;
  }
  sdata_l2_f16[tid] = sum_sq;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (static_cast<unsigned int>(tid) < s) {
      sdata_l2_f16[tid] += sdata_l2_f16[tid + s];
    }
    __syncthreads();
  }

  if (tid == 0) {
    output[out_idx] = __float2half(sqrtf(sdata_l2_f16[0]));
  }
}

__global__ void reduce_l2_f32_kernel(
    const float* __restrict__ data,
    float* __restrict__ output,
    int64_t reduce_size,
    int64_t inner,
    int64_t num_output_elements) {
  extern __shared__ float sdata_l2_f32[];

  int64_t out_idx = blockIdx.x;
  if (out_idx >= num_output_elements) return;

  int64_t oo = out_idx / inner;
  int64_t ii = out_idx - oo * inner;
  const float* slice = data + oo * reduce_size * inner + ii;
  int tid = threadIdx.x;

  float sum_sq = 0.0f;
  for (int64_t i = tid; i < reduce_size; i += blockDim.x) {
    float val = slice[i * inner];
    sum_sq += val * val;
  }
  sdata_l2_f32[tid] = sum_sq;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (static_cast<unsigned int>(tid) < s) {
      sdata_l2_f32[tid] += sdata_l2_f32[tid + s];
    }
    __syncthreads();
  }

  if (tid == 0) {
    output[out_idx] = sqrtf(sdata_l2_f32[0]);
  }
}

extern "C" int hip_reduce_l2(
    void* stream,
    const void* data,
    void* output,
    int64_t num_input_elements,
    int64_t num_output_elements,
    int64_t inner_size,
    int hip_dtype) {
  if (num_output_elements <= 0) return 0;
  if (inner_size <= 0) inner_size = 1;

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);

  if (num_input_elements % num_output_elements != 0) {
    fprintf(stderr,
            "[custom_kernels] hip_reduce_l2: input(%lld) not divisible "
            "by output(%lld)\n",
            (long long)num_input_elements, (long long)num_output_elements);
    return -1;
  }

  int64_t reduce_size = num_input_elements / num_output_elements;

  if (hip_dtype != HIP_DTYPE_FLOAT16 && hip_dtype != HIP_DTYPE_FLOAT32) {
    fprintf(stderr,
            "[custom_kernels] hip_reduce_l2: unsupported dtype=%d "
            "(only FLOAT16/FLOAT32)\n",
            hip_dtype);
    return -1;
  }

  int block_size = 256;
  if (reduce_size < 256) {
    block_size = 1;
    while (block_size < reduce_size) block_size <<= 1;
    if (block_size < 1) block_size = 1;
  }
  size_t shared_mem = block_size * sizeof(float);

  CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_reduce_l2: dtype=%s, "
          "input=%lld, output=%lld, reduce_size=%lld, block=%d\n",
          hip_dtype == HIP_DTYPE_FLOAT16 ? "FLOAT16" : "FLOAT32",
          (long long)num_input_elements, (long long)num_output_elements,
          (long long)reduce_size, block_size);

  (void)hipGetLastError();
  if (hip_dtype == HIP_DTYPE_FLOAT16) {
    hipLaunchKernelGGL(reduce_l2_f16_kernel,
                     dim3(static_cast<unsigned>(num_output_elements)),
                     dim3(block_size),
                     shared_mem, hip_stream,
                     static_cast<const __half*>(data),
                     static_cast<__half*>(output),
                     reduce_size, inner_size, num_output_elements);
  } else {
    hipLaunchKernelGGL(reduce_l2_f32_kernel,
                     dim3(static_cast<unsigned>(num_output_elements)),
                     dim3(block_size),
                     shared_mem, hip_stream,
                     static_cast<const float*>(data),
                     static_cast<float*>(output),
                     reduce_size, inner_size, num_output_elements);
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_reduce_l2 launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

// =============================================================================
// ReduceMax / ReduceProd
//
// Same block-per-output-element pattern as reduce_sum_*. Differences:
//   - Init value: -INF (max) / 1 (prod).
//   - Reduction operator: max / multiply.
//   - FP16 path accumulates in float (NaN-propagating max).
//   - Per ORT _Max<float>: if (isnan(a) || isnan(b)) -> NaN. We follow that.
//
// Ported from onnxruntime/core/providers/cuda/reduction/reduction_ops.cc /
// reduction_functions.cu @ v1.22.2 -- with the same block-reduce structure
// as reduce_sum above.
// =============================================================================

template <typename T>
__device__ inline T reduce_op_max(T a, T b) {
  return a > b ? a : b;
}

template <>
__device__ inline float reduce_op_max<float>(float a, float b) {
  // NaN-propagating: ORT _Max<float> returns NaN if either operand is NaN.
  // Use the <cmath> macro instead of std::numeric_limits<float>::quiet_NaN():
  // the latter is an unannotated `constexpr` member function, and the host
  // build for MSVC 14.51 disables clang's implicit constexpr->__host__ __device__
  // promotion (see lib/Runtime/Kernels/cmake/hip_utils.cmake), which
  // would otherwise make this call host-only and break device compilation.
  return (isnan(a) || isnan(b)) ? NAN : (a > b ? a : b);
}

template <typename T>
__device__ inline T reduce_op_min(T a, T b) {
  return a < b ? a : b;
}

template <>
__device__ inline float reduce_op_min<float>(float a, float b) {
  return (isnan(a) || isnan(b)) ? NAN : (a < b ? a : b);
}

template <typename T> __device__ inline T reduce_init_max();
template <> __device__ inline int64_t reduce_init_max<int64_t>() {
  return INT64_MIN;
}
template <> __device__ inline int32_t reduce_init_max<int32_t>() {
  return INT32_MIN;
}
template <> __device__ inline float reduce_init_max<float>() {
  return -INFINITY;
}
// 8- and 16-bit storage of quantized tensors (max and min only).
template <> __device__ inline int8_t reduce_init_max<int8_t>() {
  return INT8_MIN;
}
template <> __device__ inline uint8_t reduce_init_max<uint8_t>() {
  return 0;
}
template <> __device__ inline int16_t reduce_init_max<int16_t>() {
  return INT16_MIN;
}
template <> __device__ inline uint16_t reduce_init_max<uint16_t>() {
  return 0;
}

template <typename T> __device__ inline T reduce_init_min();
template <> __device__ inline int64_t reduce_init_min<int64_t>() {
  return INT64_MAX;
}
template <> __device__ inline int32_t reduce_init_min<int32_t>() {
  return INT32_MAX;
}
template <> __device__ inline float reduce_init_min<float>() {
  return INFINITY;
}
template <> __device__ inline int8_t reduce_init_min<int8_t>() {
  return INT8_MAX;
}
template <> __device__ inline uint8_t reduce_init_min<uint8_t>() {
  return UINT8_MAX;
}
template <> __device__ inline int16_t reduce_init_min<int16_t>() {
  return INT16_MAX;
}
template <> __device__ inline uint16_t reduce_init_min<uint16_t>() {
  return UINT16_MAX;
}

template <typename T>
__device__ inline T reduce_op_prod(T a, T b) {
  return a * b;
}

template <typename T> __device__ inline T reduce_init_prod();
template <> __device__ inline int64_t reduce_init_prod<int64_t>() { return 1; }
template <> __device__ inline int32_t reduce_init_prod<int32_t>() { return 1; }
template <> __device__ inline float reduce_init_prod<float>() { return 1.0f; }
// Never launched: the product wrapper has no narrow integer type. The
// dispatch below is one template for the three reductions.
template <> __device__ inline int8_t reduce_init_prod<int8_t>() { return 1; }
template <> __device__ inline uint8_t reduce_init_prod<uint8_t>() { return 1; }
template <> __device__ inline int16_t reduce_init_prod<int16_t>() { return 1; }
template <> __device__ inline uint16_t reduce_init_prod<uint16_t>() { return 1; }

// -----------------------------------------------------------------------------
// Templated block-reduce kernel. Uses a function-pointer style template arg
// (a pointer to a __device__ functor object) would be heavier than needed --
// instead we pass the op as an enum and dispatch in-kernel.

enum BlockReduceOp { OP_MAX = 0, OP_MIN = 1, OP_PROD = 2 };

template <typename T, typename ACC, BlockReduceOp OP>
__device__ inline ACC do_op(ACC a, ACC b) {
  if constexpr (OP == OP_MAX) {
    return reduce_op_max<ACC>(a, b);
  } else if constexpr (OP == OP_MIN) {
    return reduce_op_min<ACC>(a, b);
  } else {
    return reduce_op_prod<ACC>(a, b);
  }
}

template <typename T, typename ACC, BlockReduceOp OP>
__device__ inline ACC init_val() {
  if constexpr (OP == OP_MAX) {
    return reduce_init_max<ACC>();
  } else if constexpr (OP == OP_MIN) {
    return reduce_init_min<ACC>();
  } else {
    return reduce_init_prod<ACC>();
  }
}

// Integer reduction (same type for accumulator and storage).
template <typename T, BlockReduceOp OP>
__global__ void
reduce_int_kernel(const T *__restrict__ data, T *__restrict__ output,
                  int64_t reduce_size, int64_t inner,
                  int64_t num_output_elements) {
  extern __shared__ unsigned char sdata_raw[];
  T *sdata = reinterpret_cast<T *>(sdata_raw);

  int64_t out_idx = blockIdx.x;
  if (out_idx >= num_output_elements)
    return;

  int64_t oo = out_idx / inner;
  int64_t ii = out_idx - oo * inner;
  const T *slice = data + oo * reduce_size * inner + ii;
  int tid = threadIdx.x;

  T acc = init_val<T, T, OP>();
  for (int64_t i = tid; i < reduce_size; i += blockDim.x) {
    acc = do_op<T, T, OP>(acc, slice[i * inner]);
  }
  sdata[tid] = acc;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (static_cast<unsigned int>(tid) < s) {
      sdata[tid] = do_op<T, T, OP>(sdata[tid], sdata[tid + s]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    output[out_idx] = sdata[0];
  }
}

// FP16 reduction: accumulate in float, narrow on write.
template <BlockReduceOp OP>
__global__ void reduce_f16_kernel(const __half *__restrict__ data,
                                  __half *__restrict__ output,
                                  int64_t reduce_size,
                                  int64_t inner,
                                  int64_t num_output_elements) {
  extern __shared__ float sdata_f[];

  int64_t out_idx = blockIdx.x;
  if (out_idx >= num_output_elements)
    return;

  int64_t oo = out_idx / inner;
  int64_t ii = out_idx - oo * inner;
  const __half *slice = data + oo * reduce_size * inner + ii;
  int tid = threadIdx.x;

  float acc = init_val<float, float, OP>();
  for (int64_t i = tid; i < reduce_size; i += blockDim.x) {
    acc = do_op<float, float, OP>(acc, __half2float(slice[i * inner]));
  }
  sdata_f[tid] = acc;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (static_cast<unsigned int>(tid) < s) {
      sdata_f[tid] = do_op<float, float, OP>(sdata_f[tid], sdata_f[tid + s]);
    }
    __syncthreads();
  }
  if (tid == 0) {
    output[out_idx] = __float2half(sdata_f[0]);
  }
}

template <BlockReduceOp OP>
static int hip_block_reduce_launch(void *stream, const void *data,
                                   void *output, int64_t num_input_elements,
                                   int64_t num_output_elements,
                                   int64_t inner_size,
                                   int hip_dtype, const char *op_name) {
  if (num_output_elements <= 0)
    return 0;
  if (inner_size <= 0) inner_size = 1;

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);

  if (num_input_elements % num_output_elements != 0) {
    fprintf(stderr,
            "[custom_kernels] hip_%s: input(%lld) not divisible by "
            "output(%lld)\n",
            op_name, (long long)num_input_elements,
            (long long)num_output_elements);
    return -1;
  }
  int64_t reduce_size = num_input_elements / num_output_elements;

  auto pick_block_size = [reduce_size]() {
    int block_size = 256;
    if (reduce_size < 256) {
      block_size = 1;
      while (block_size < reduce_size)
        block_size <<= 1;
      if (block_size < 1)
        block_size = 1;
    }
    return block_size;
  };
  int block_size = pick_block_size();

  switch (hip_dtype) {
  case HIP_DTYPE_INT64: {
    size_t shared_mem = block_size * sizeof(int64_t);
    CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_%s: dtype=INT64, "
                             "input=%lld, output=%lld, reduce_size=%lld, "
                             "block=%d\n",
                             op_name, (long long)num_input_elements,
                             (long long)num_output_elements,
                             (long long)reduce_size, block_size);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_int_kernel<int64_t, OP>),
                       dim3(static_cast<unsigned>(num_output_elements)),
                       dim3(block_size), shared_mem, hip_stream,
                       static_cast<const int64_t *>(data),
                       static_cast<int64_t *>(output), reduce_size,
                       inner_size, num_output_elements);
    break;
  }
  case HIP_DTYPE_INT32: {
    size_t shared_mem = block_size * sizeof(int32_t);
    CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_%s: dtype=INT32, "
                             "input=%lld, output=%lld, reduce_size=%lld, "
                             "block=%d\n",
                             op_name, (long long)num_input_elements,
                             (long long)num_output_elements,
                             (long long)reduce_size, block_size);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_int_kernel<int32_t, OP>),
                       dim3(static_cast<unsigned>(num_output_elements)),
                       dim3(block_size), shared_mem, hip_stream,
                       static_cast<const int32_t *>(data),
                       static_cast<int32_t *>(output), reduce_size,
                       inner_size, num_output_elements);
    break;
  }
  case HIP_DTYPE_FLOAT32: {
    size_t shared_mem = block_size * sizeof(float);
    CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_%s: dtype=FLOAT32, "
                             "input=%lld, output=%lld, reduce_size=%lld, "
                             "block=%d\n",
                             op_name, (long long)num_input_elements,
                             (long long)num_output_elements,
                             (long long)reduce_size, block_size);
    (void)hipGetLastError();
    hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_int_kernel<float, OP>),
                       dim3(static_cast<unsigned>(num_output_elements)),
                       dim3(block_size), shared_mem, hip_stream,
                       static_cast<const float *>(data),
                       static_cast<float *>(output), reduce_size, inner_size,
                       num_output_elements);
    break;
  }
  case HIP_DTYPE_FLOAT16: {
    size_t shared_mem = block_size * sizeof(float);
    CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_%s: dtype=FLOAT16, "
                             "input=%lld, output=%lld, reduce_size=%lld, "
                             "block=%d\n",
                             op_name, (long long)num_input_elements,
                             (long long)num_output_elements,
                             (long long)reduce_size, block_size);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_f16_kernel<OP>),
                       dim3(static_cast<unsigned>(num_output_elements)),
                       dim3(block_size), shared_mem, hip_stream,
                       static_cast<const __half *>(data),
                       static_cast<__half *>(output), reduce_size,
                       inner_size, num_output_elements);
    break;
  }
  case HIP_DTYPE_INT8: {
    size_t shared_mem = block_size * sizeof(int8_t);
    (void)hipGetLastError();
    hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_int_kernel<int8_t, OP>),
                       dim3(static_cast<unsigned>(num_output_elements)),
                       dim3(block_size), shared_mem, hip_stream,
                       static_cast<const int8_t *>(data),
                       static_cast<int8_t *>(output), reduce_size, inner_size,
                       num_output_elements);
    break;
  }
  case HIP_DTYPE_UINT8: {
    size_t shared_mem = block_size * sizeof(uint8_t);
    (void)hipGetLastError();
    hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_int_kernel<uint8_t, OP>),
                       dim3(static_cast<unsigned>(num_output_elements)),
                       dim3(block_size), shared_mem, hip_stream,
                       static_cast<const uint8_t *>(data),
                       static_cast<uint8_t *>(output), reduce_size, inner_size,
                       num_output_elements);
    break;
  }
  case HIP_DTYPE_INT16: {
    size_t shared_mem = block_size * sizeof(int16_t);
    (void)hipGetLastError();
    hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_int_kernel<int16_t, OP>),
                       dim3(static_cast<unsigned>(num_output_elements)),
                       dim3(block_size), shared_mem, hip_stream,
                       static_cast<const int16_t *>(data),
                       static_cast<int16_t *>(output), reduce_size, inner_size,
                       num_output_elements);
    break;
  }
  case HIP_DTYPE_UINT16: {
    size_t shared_mem = block_size * sizeof(uint16_t);
    (void)hipGetLastError();
    hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_int_kernel<uint16_t, OP>),
                       dim3(static_cast<unsigned>(num_output_elements)),
                       dim3(block_size), shared_mem, hip_stream,
                       static_cast<const uint16_t *>(data),
                       static_cast<uint16_t *>(output), reduce_size, inner_size,
                       num_output_elements);
    break;
  }
  default:
    fprintf(stderr, "[custom_kernels] hip_%s: unsupported dtype=%d\n",
            op_name, hip_dtype);
    return -1;
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_%s launch failed: %s\n", op_name,
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

extern "C" int hip_reduce_max(void *stream, const void *data, void *output,
                              int64_t num_input_elements,
                              int64_t num_output_elements, int64_t inner_size,
                              int hip_dtype) {
  return hip_block_reduce_launch<OP_MAX>(stream, data, output,
                                         num_input_elements,
                                         num_output_elements, inner_size,
                                         hip_dtype, "reduce_max");
}

extern "C" int hip_reduce_min(void *stream, const void *data, void *output,
                              int64_t num_input_elements,
                              int64_t num_output_elements, int64_t inner_size,
                              int hip_dtype) {
  return hip_block_reduce_launch<OP_MIN>(stream, data, output,
                                         num_input_elements,
                                         num_output_elements, inner_size,
                                         hip_dtype, "reduce_min");
}

extern "C" int hip_reduce_prod(void *stream, const void *data, void *output,
                               int64_t num_input_elements,
                               int64_t num_output_elements, int64_t inner_size,
                               int hip_dtype) {
  return hip_block_reduce_launch<OP_PROD>(stream, data, output,
                                          num_input_elements,
                                          num_output_elements, inner_size,
                                          hip_dtype, "reduce_prod");
}
