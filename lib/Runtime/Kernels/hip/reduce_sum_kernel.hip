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
// FP16 / FP32 sum and mean reduction
// =============================================================================
//
// ReduceSum and ReduceMean share these kernels: both dtypes accumulate in float
// and divide by `denom` before narrowing (1 for a sum, reduce_size = num_input /
// num_output for a mean). Keeping the mean division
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

template <typename T> struct ReduceElem;
template <> struct ReduceElem<__half> {
  static __device__ __forceinline__ float load(__half v) {
    return __half2float(v);
  }
  static __device__ __forceinline__ __half store(float v) {
    return __float2half(v);
  }
};
template <> struct ReduceElem<float> {
  static __device__ __forceinline__ float load(float v) { return v; }
  static __device__ __forceinline__ float store(float v) { return v; }
};

// Unsigned integer type of the requested byte width, used to issue a single
// 2/4/8/16-byte load for VEC consecutive elements.
template <int BYTES> struct ReduceRaw;
template <> struct ReduceRaw<2> { using type = unsigned short; };
template <> struct ReduceRaw<4> { using type = unsigned int; };
template <> struct ReduceRaw<8> { using type = uint2; };
template <> struct ReduceRaw<16> { using type = uint4; };

// Loads VEC consecutive elements with one access. `p` must be aligned to
// sizeof(T) * VEC; the host launcher only selects VEC > 1 when it is.
template <typename T, int VEC>
__device__ __forceinline__ void reduce_load_vec(const T* p, float (&out)[VEC]) {
  using Raw = typename ReduceRaw<static_cast<int>(sizeof(T)) * VEC>::type;
  const Raw raw = *reinterpret_cast<const Raw*>(p);
  T tmp[VEC];
  __builtin_memcpy(tmp, &raw, sizeof(raw));
#pragma unroll
  for (int v = 0; v < VEC; ++v)
    out[v] = ReduceElem<T>::load(tmp[v]);
}

// Strided reduce: x is [outer, R, inner], y is [outer, inner]. Block
// (blockIdx.x) covers TX * VEC consecutive columns of one outer slice, with
// blockDim = (TX, RS); `colBlocks` blocks make up one outer slice.
template <typename T, int VEC>
__global__ void reduce_float_strided_kernel(const T* __restrict__ x,
                                            T* __restrict__ y, int64_t R,
                                            int64_t inner, int colBlocks,
                                            float denom) {
  extern __shared__ float reduce_part[];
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
      reduce_load_vec<T, VEC>(base + r * inner, f);
#pragma unroll
      for (int v = 0; v < VEC; ++v)
        acc[v] += f[v];
    }
  }

  if (RS == 1) {
    if (col < inner) {
#pragma unroll
      for (int v = 0; v < VEC; ++v)
        y[oo * inner + col + v] = ReduceElem<T>::store(acc[v] / denom);
    }
    return;
  }

  // Layout [RS][TX * VEC]: lane-contiguous, so there are no bank conflicts.
#pragma unroll
  for (int v = 0; v < VEC; ++v)
    reduce_part[threadIdx.y * (TX * VEC) + threadIdx.x * VEC + v] = acc[v];
  __syncthreads();
  if (threadIdx.y == 0 && col < inner) {
#pragma unroll
    for (int v = 0; v < VEC; ++v) {
      float s = 0.f;
      for (int k = 0; k < RS; ++k)
        s += reduce_part[k * (TX * VEC) + threadIdx.x * VEC + v];
      y[oo * inner + col + v] = ReduceElem<T>::store(s / denom);
    }
  }
}

// Block-wide sum via warp shuffles; the result is valid in thread 0. `lds`
// must hold one float per warp (at most 32 for a 1024-thread block).
__device__ __forceinline__ float reduce_block_sum(float v, float* lds) {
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
// With one chunk per row the result is written directly; otherwise the fp32
// partial sum goes to `partial[row * chunks + chunk]` for the final kernel.
// `chunkLen` is a multiple of VEC.
template <typename T, int VEC>
__global__ void reduce_float_rows_kernel(const T* __restrict__ x,
                                         T* __restrict__ y,
                                         float* __restrict__ partial,
                                         int64_t R, int64_t chunkLen,
                                         int chunks, float denom) {
  __shared__ float lds[32];
  const int64_t row = blockIdx.x;
  const int64_t begin = static_cast<int64_t>(blockIdx.y) * chunkLen;
  const int64_t end = begin + chunkLen < R ? begin + chunkLen : R;
  const T* p = x + row * R;

  float s = 0.f;
  int64_t i = begin + static_cast<int64_t>(threadIdx.x) * VEC;
  for (; i + VEC <= end; i += static_cast<int64_t>(blockDim.x) * VEC) {
    float f[VEC];
    reduce_load_vec<T, VEC>(p + i, f);
#pragma unroll
    for (int v = 0; v < VEC; ++v)
      s += f[v];
  }
  // Elements after the last whole vector of the chunk.
  const int64_t tail = begin + ((end - begin) / VEC) * VEC;
  for (int64_t k = tail + threadIdx.x; k < end; k += blockDim.x)
    s += ReduceElem<T>::load(p[k]);

  s = reduce_block_sum(s, lds);
  if (threadIdx.x == 0) {
    if (chunks == 1)
      y[row] = ReduceElem<T>::store(s / denom);
    else
      partial[row * chunks + blockIdx.y] = s;
  }
}

// Combines the per-chunk partial sums of one row (block).
template <typename T>
__global__ void reduce_float_rows_final_kernel(const float* __restrict__ partial,
                                               T* __restrict__ y, int chunks,
                                               float denom) {
  __shared__ float lds[32];
  float s = 0.f;
  for (int i = threadIdx.x; i < chunks; i += blockDim.x)
    s += partial[static_cast<int64_t>(blockIdx.x) * chunks + i];
  s = reduce_block_sum(s, lds);
  if (threadIdx.x == 0)
    y[blockIdx.x] = ReduceElem<T>::store(s / denom);
}

// Short contiguous rows: one thread per output element.
template <typename T>
__global__ void reduce_float_small_kernel(const T* __restrict__ x,
                                          T* __restrict__ y, int64_t R,
                                          int64_t num_output_elements,
                                          float denom) {
  const int64_t idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= num_output_elements)
    return;
  const T* p = x + idx * R;
  float s = 0.f;
  for (int64_t r = 0; r < R; ++r)
    s += ReduceElem<T>::load(p[r]);
  y[idx] = ReduceElem<T>::store(s / denom);
}

// Short contiguous rows of 9 to 32 elements: a group of the next power of two
// >= R lanes per output, one element per lane, summed with shuffles. With one
// thread per output (above) the lanes of a wave read R elements apart from each
// other; for deformable attention's [.., 300, 16] sums that was 43 % slower than
// a block per output, and the lane groups are faster than both. `group` divides
// the wave, so a group never straddles two waves.
template <typename T>
__global__ void __launch_bounds__(256)
reduce_float_small_lanes_kernel(const T* __restrict__ x, T* __restrict__ y,
                                int64_t R, int group,
                                int64_t num_output_elements, float denom) {
  const int lane = threadIdx.x % group;
  const int64_t groups_per_grid =
      static_cast<int64_t>(gridDim.x) * (blockDim.x / group);
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * (blockDim.x / group) +
                     threadIdx.x / group;
       idx < num_output_elements; idx += groups_per_grid) {
    float v = lane < R ? ReduceElem<T>::load(x[idx * R + lane]) : 0.f;
    for (int offset = group / 2; offset > 0; offset >>= 1)
      v += __shfl_xor(v, offset, group);
    if (lane == 0)
      y[idx] = ReduceElem<T>::store(v / denom);
  }
}

namespace {

constexpr int64_t kReduceSmallRows = 32;
// Up to this many elements one thread per output measured faster than the lane
// groups on gfx1151 (maptr's [48, 32, 20000, 8], fp16: 22.9 against 25.8 ms for
// the whole model).
constexpr int64_t kReduceSmallRowPerThreadMax = 8;
// Rows reduce: split a row across blocks only when there are fewer rows than
// this, into at most kReduceTargetBlocks blocks overall and chunks of at least
// kReduceMinChunk elements (smaller chunks do not amortize the second pass).
constexpr int64_t kReduceSplitMaxRows = 256;
constexpr int64_t kReduceTargetBlocks = 512;
constexpr int64_t kReduceMinChunk = 4096;

// Power-of-two rounding of a thread or lane count. Every caller applies a cap of
// at most 1024 threads afterwards, so the input is clamped first: that keeps the
// shift within int range for any int64 extent (an unclamped int64 reaches 2^31
// and overflows, and the ceil loop never terminates).
constexpr int64_t kReducePow2Clamp = 1024;

int reduce_pow2_floor(int64_t v) {
  const int64_t c = std::min<int64_t>(v, kReducePow2Clamp);
  int p = 1;
  while ((static_cast<int64_t>(p) << 1) <= c)
    p <<= 1;
  return p;
}

int reduce_pow2_ceil(int64_t v) {
  const int64_t c = std::min<int64_t>(v, kReducePow2Clamp);
  int p = 1;
  while (p < c)
    p <<= 1;
  return p;
}

// Number of blocks a row is split into, before rounding the chunk length up to
// a vector multiple (which can only lower it).
int64_t reduce_planned_chunks(int64_t outer, int64_t R) {
  if (outer >= kReduceSplitMaxRows || R < 2 * kReduceMinChunk)
    return 1;
  const int64_t chunks =
      std::min((kReduceTargetBlocks + outer - 1) / outer, R / kReduceMinChunk);
  return std::max<int64_t>(chunks, 1);
}

// Widest vector (in elements, at most 16 bytes) such that `ok(vec)` holds.
template <typename Pred> int reduce_pick_vec(int max_vec, Pred ok) {
  int vec = max_vec;
  while (vec > 1 && !ok(vec))
    vec >>= 1;
  return vec;
}

template <typename T, int VEC>
int launch_reduce_strided(hipStream_t stream, const T* x, T* y, int64_t outer,
                          int64_t R, int64_t inner, float denom) {
  // One block spans TX lanes of VEC columns each; narrow inner dims use fewer
  // lanes rather than leaving most of the block idle.
  const int64_t lanes = (inner + VEC - 1) / VEC;
  const int tx = static_cast<int>(std::min<int64_t>(64, reduce_pow2_ceil(lanes)));
  const int64_t col_blocks = (lanes + tx - 1) / tx;
  const int64_t blocks = col_blocks * outer;

  // Rows of R per block. Start at ~256 threads per block, then widen while the
  // grid is too small to fill the GPU, keeping at least 4 rows per thread and
  // the shared-memory staging buffer within 32 KiB.
  const int max_threads_y = std::max(1, 1024 / tx);
  const int max_lds_y =
      std::max<int>(1, static_cast<int>(32768 / (tx * VEC * sizeof(float))));
  const int max_ry = std::min({max_threads_y, max_lds_y,
                               reduce_pow2_floor(std::max<int64_t>(R, 1))});
  int ry = std::min(max_ry, reduce_pow2_floor(std::max(1, 256 / tx)));
  while (blocks * ry < kReduceTargetBlocks && ry * 2 <= max_ry &&
         R / (ry * 2) >= 4)
    ry *= 2;

  if (blocks > 0x7fffffffLL)
    return -1;
  const size_t shared =
      ry > 1 ? static_cast<size_t>(ry) * tx * VEC * sizeof(float) : 0;
  CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] reduce: strided vec=%d "
                           "tx=%d ry=%d blocks=%lld\n",
                           VEC, tx, ry, (long long)blocks);
  hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_float_strided_kernel<T, VEC>),
                     dim3(static_cast<unsigned>(blocks)), dim3(tx, ry), shared,
                     stream, x, y, R, inner, static_cast<int>(col_blocks),
                     denom);
  return 0;
}

template <typename T>
int dispatch_reduce_strided(hipStream_t stream, const T* x, T* y, int64_t outer,
                            int64_t R, int64_t inner, float denom) {
  constexpr int kMaxVec = 16 / sizeof(T);
  const auto addr = reinterpret_cast<std::uintptr_t>(x);
  // Widest aligned vector that still leaves a full row of 64 lanes across the
  // columns; narrower inner dims fall back to vec == 1 and fewer lanes.
  const int v = reduce_pick_vec(kMaxVec, [&](int vv) {
    return inner % vv == 0 && addr % (vv * sizeof(T)) == 0 &&
           inner / vv >= 64;
  });
  switch (v) {
  case 8:
    if constexpr (kMaxVec >= 8)
      return launch_reduce_strided<T, 8>(stream, x, y, outer, R, inner, denom);
    [[fallthrough]];
  case 4:
    if constexpr (kMaxVec >= 4)
      return launch_reduce_strided<T, 4>(stream, x, y, outer, R, inner, denom);
    [[fallthrough]];
  case 2:
    return launch_reduce_strided<T, 2>(stream, x, y, outer, R, inner, denom);
  default:
    return launch_reduce_strided<T, 1>(stream, x, y, outer, R, inner, denom);
  }
}

template <typename T, int VEC>
int launch_reduce_rows(hipStream_t stream, const T* x, T* y, float* scratch,
                       size_t scratch_bytes, int64_t outer, int64_t R,
                       float denom) {
  int64_t chunks = reduce_planned_chunks(outer, R);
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
  // The shuffle reductions use warpSize (32 or 64 depending on the device), so a
  // block must span at least one full 64-lane wave; fewer threads would make
  // the offset-32 step read lanes that do not exist on wave64 devices.
  const int block =
      chunks > 1 ? 256
                 : std::max(64, std::min<int>(256, reduce_pow2_ceil((R + VEC - 1) /
                                                                  VEC)));
  CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] reduce: rows vec=%d "
                           "block=%d chunks=%lld outer=%lld\n",
                           VEC, block, (long long)chunks, (long long)outer);
  if (outer > 0x7fffffffLL)
    return -1;
  hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_float_rows_kernel<T, VEC>),
                     dim3(static_cast<unsigned>(outer),
                          static_cast<unsigned>(chunks)),
                     dim3(block), 0, stream, x, y, scratch, R, chunk_len,
                     static_cast<int>(chunks), denom);
  if (chunks > 1) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_float_rows_final_kernel<T>),
                       dim3(static_cast<unsigned>(outer)), dim3(64), 0, stream,
                       scratch, y, static_cast<int>(chunks), denom);
  }
  return 0;
}

template <typename T>
int dispatch_reduce_rows(hipStream_t stream, const T* x, T* y, float* scratch,
                         size_t scratch_bytes, int64_t outer, int64_t R,
                         float denom) {
  constexpr int kMaxVec = 16 / sizeof(T);
  const auto addr = reinterpret_cast<std::uintptr_t>(x);
  // Rows are R elements apart, so every row start is vector aligned iff the
  // base is and R is a multiple of the vector width.
  const int v = reduce_pick_vec(kMaxVec, [&](int vv) {
    return R % vv == 0 && addr % (vv * sizeof(T)) == 0;
  });
  switch (v) {
  case 8:
    if constexpr (kMaxVec >= 8)
      return launch_reduce_rows<T, 8>(
          stream, x, y, scratch, scratch_bytes, outer, R, denom);
    [[fallthrough]];
  case 4:
    if constexpr (kMaxVec >= 4)
      return launch_reduce_rows<T, 4>(
          stream, x, y, scratch, scratch_bytes, outer, R, denom);
    [[fallthrough]];
  case 2:
    return launch_reduce_rows<T, 2>(stream, x, y, scratch, scratch_bytes, outer,
                                    R, denom);
  default:
    return launch_reduce_rows<T, 1>(stream, x, y, scratch, scratch_bytes, outer,
                                    R, denom);
  }
}

// Sums each reduced slice in float and writes sum / denom (R for a mean, 1 for
// a sum).
template <typename T>
int launch_float_reduce(hipStream_t stream, const void* data, void* output,
                        int64_t outer, int64_t R, int64_t inner, void* scratch,
                        size_t scratch_bytes, float denom) {
  const T* x = static_cast<const T*>(data);
  T* y = static_cast<T*>(output);
  if (inner > 1)
    return dispatch_reduce_strided<T>(stream, x, y, outer, R, inner, denom);
  if (R <= kReduceSmallRows) {
    const int64_t n = outer;
    if (R > kReduceSmallRowPerThreadMax) {
      int group = 1;
      while (group < R)
        group <<= 1;
      const int64_t per_block = 256 / group;
      const int64_t blocks =
          std::min<int64_t>((n + per_block - 1) / per_block, int64_t{1} << 20);
      hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_float_small_lanes_kernel<T>),
                         dim3(static_cast<unsigned>(blocks)), dim3(256), 0,
                         stream, x, y, R, group, n, denom);
      return 0;
    }
    hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_float_small_kernel<T>),
                       dim3(static_cast<unsigned>((n + 255) / 256)), dim3(256),
                       0, stream, x, y, R, n, denom);
    return 0;
  }
  return dispatch_reduce_rows<T>(stream, x, y, static_cast<float*>(scratch),
                                 scratch_bytes, outer, R, denom);
}

} // namespace

// Bytes of scratch hip_reduce_sum / hip_reduce_mean can use for this shape (0 if
// none). Pass at least this much to get the split-row path; a smaller or null
// scratch is safe and just selects one block per row.
extern "C" size_t hip_reduce_scratch_bytes(int64_t num_input_elements,
                                           int64_t num_output_elements,
                                           int64_t inner_size) {
  if (num_output_elements <= 0 || num_input_elements % num_output_elements != 0)
    return 0;
  if (inner_size <= 0)
    inner_size = 1;
  const int64_t R = num_input_elements / num_output_elements;
  if (inner_size != 1 || R <= kReduceSmallRows)
    return 0;
  const int64_t chunks = reduce_planned_chunks(num_output_elements, R);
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
  const float denom = static_cast<float>(reduce_size);
  int rc = hip_dtype == HIP_DTYPE_FLOAT16
               ? launch_float_reduce<__half>(hip_stream, data, output, outer,
                                             reduce_size, inner_size, scratch,
                                             scratch_bytes, denom)
               : launch_float_reduce<float>(hip_stream, data, output, outer,
                                            reduce_size, inner_size, scratch,
                                            scratch_bytes, denom);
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
// Sum reduction host launcher
// =============================================================================

extern "C" int hip_reduce_sum(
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

  if (num_input_elements % num_output_elements != 0) {
    fprintf(stderr,
            "[custom_kernels] hip_reduce_sum: input(%lld) not divisible "
            "by output(%lld)\n",
            (long long)num_input_elements, (long long)num_output_elements);
    return -1;
  }

  int64_t reduce_size = num_input_elements / num_output_elements;

  // Clear any stale error so the check after the launch reports this launch.
  (void)hipGetLastError();

  if (hip_dtype == HIP_DTYPE_FLOAT16 || hip_dtype == HIP_DTYPE_FLOAT32) {
    if (num_output_elements % inner_size != 0) {
      fprintf(stderr,
              "[custom_kernels] hip_reduce_sum: output(%lld) not divisible "
              "by inner(%lld)\n",
              (long long)num_output_elements, (long long)inner_size);
      return -1;
    }
    const int64_t outer = num_output_elements / inner_size;
    CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_reduce_sum: dtype=%s, "
            "input=%lld, output=%lld, reduce_size=%lld, inner=%lld\n",
            hip_dtype == HIP_DTYPE_FLOAT16 ? "FLOAT16" : "FLOAT32",
            (long long)num_input_elements, (long long)num_output_elements,
            (long long)reduce_size, (long long)inner_size);
    int rc = hip_dtype == HIP_DTYPE_FLOAT16
                 ? launch_float_reduce<__half>(hip_stream, data, output, outer,
                                               reduce_size, inner_size, scratch,
                                               scratch_bytes, 1.0f)
                 : launch_float_reduce<float>(hip_stream, data, output, outer,
                                              reduce_size, inner_size, scratch,
                                              scratch_bytes, 1.0f);
    if (rc != 0) {
      fprintf(stderr,
              "[custom_kernels] hip_reduce_sum: launch grid too large\n");
      return rc;
    }
  } else {
    // Integer sums keep one block per output element. Block size: cap at 256,
    // then round up to the next power of two when reduce_size is small so the
    // in-kernel tree reduction has a power-of-two range.
    int block_size = 256;
    if (reduce_size < 256) {
      block_size = 1;
      while (block_size < reduce_size) block_size <<= 1;
    }

    switch (hip_dtype) {
      case HIP_DTYPE_INT64: {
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
        if (reduce_size >= kReduceShflThreshold && inner_size == 1) {
          hipLaunchKernelGGL(reduce_sum_i64_shfl_kernel,
                             dim3(static_cast<unsigned>(num_output_elements)),
                             dim3(block_size), shared_mem, hip_stream,
                             static_cast<const int64_t*>(data),
                             static_cast<int64_t*>(output), reduce_size,
                             inner_size, num_output_elements);
        } else {
          hipLaunchKernelGGL(reduce_sum_i64_kernel,
                             dim3(static_cast<unsigned>(num_output_elements)),
                             dim3(block_size), shared_mem, hip_stream,
                             static_cast<const int64_t*>(data),
                             static_cast<int64_t*>(output), reduce_size,
                             inner_size, num_output_elements);
        }
        break;
      }
      case HIP_DTYPE_INT32: {
        // Shared mem holds int64 accumulators (one per thread) for
        // overflow-safe accumulation; output is narrowed to int32 by the
        // kernel.
        size_t shared_mem = block_size * sizeof(int64_t);

        CUSTOM_KERNELS_DEBUG_LOG("[custom_kernels] hip_reduce_sum: dtype=INT32, "
                "input=%lld, output=%lld, reduce_size=%lld, "
                "grid=%lld, block=%d, smem=%zu\n",
                (long long)num_input_elements, (long long)num_output_elements,
                (long long)reduce_size, (long long)num_output_elements,
                block_size, shared_mem);

        hipLaunchKernelGGL(reduce_sum_i32_kernel,
                           dim3(static_cast<unsigned>(num_output_elements)),
                           dim3(block_size), shared_mem, hip_stream,
                           static_cast<const int32_t*>(data),
                           static_cast<int32_t*>(output), reduce_size,
                           inner_size, num_output_elements);
        break;
      }
      default:
        fprintf(stderr,
                "[custom_kernels] hip_reduce_sum: unsupported dtype=%d\n",
                hip_dtype);
        return -1;
    }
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
// FP16 / FP32 L2 norm reduction (ReduceL2)
// =============================================================================
//
// One block per output element; accumulates sum(x^2) in float and writes
// sqrt(sum).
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

// -----------------------------------------------------------------------------
// Quantized ReduceSum / ReduceMean: Q(reduce(DQ(x))) in one kernel.
//
// A block reduces one slice. The codes are added as 64-bit integers, so the
// sum is exact for any slice length, and one conversion in double turns it
// into the output code: round to nearest even, add the zero point, saturate.
template <typename T>
__device__ inline T qreduce_code(long long sum, int64_t reduce_size, int mean,
                                 double multiplier, int64_t input_zp,
                                 int64_t output_zp, int64_t low, int64_t high);

// ACC is the accumulator of the threads and of the tree reduction: int32_t
// when no slice can overflow it (the launcher checks), else long long.
template <typename T, typename ACC>
__global__ void qreduce_kernel(const T *__restrict__ data,
                               T *__restrict__ output, int64_t reduce_size,
                               int64_t inner, int64_t num_output_elements,
                               int mean, double multiplier, int64_t input_zp,
                               int64_t output_zp, int64_t low, int64_t high) {
  extern __shared__ unsigned char sdata_qreduce_raw[];
  ACC *sdata_qreduce = reinterpret_cast<ACC *>(sdata_qreduce_raw);

  int64_t out_idx = blockIdx.x;
  if (out_idx >= num_output_elements)
    return;

  int64_t oo = out_idx / inner;
  int64_t ii = out_idx - oo * inner;
  const T *slice = data + oo * reduce_size * inner + ii;
  int tid = threadIdx.x;

  ACC sum = 0;
  for (int64_t i = tid; i < reduce_size; i += blockDim.x) {
    sum += static_cast<ACC>(slice[i * inner]);
  }
  sdata_qreduce[tid] = sum;
  __syncthreads();

  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (static_cast<unsigned int>(tid) < s) {
      sdata_qreduce[tid] += sdata_qreduce[tid + s];
    }
    __syncthreads();
  }

  if (tid == 0) {
    output[out_idx] =
        qreduce_code<T>(static_cast<long long>(sdata_qreduce[0]), reduce_size, mean, multiplier,
                        input_zp, output_zp, low, high);
  }
}

template <typename T>
__device__ inline T qreduce_code(long long sum, int64_t reduce_size, int mean,
                                 double multiplier, int64_t input_zp,
                                 int64_t output_zp, int64_t low, int64_t high) {
  double centered = static_cast<double>(sum) -
                    static_cast<double>(reduce_size) *
                        static_cast<double>(input_zp);
  if (mean)
    centered /= static_cast<double>(reduce_size);
  double code =
      nearbyint(centered * multiplier) + static_cast<double>(output_zp);
  // fmax first, so that a NaN (the mean of an empty slice) is the lowest
  // code, as the quantize makes it.
  code = fmin(fmax(code, static_cast<double>(low)), static_cast<double>(high));
  return static_cast<T>(static_cast<long long>(code));
}

// The sum of the codes of T packed in a 64-bit word, as unsigned values. A
// signed code is read with its sign bit flipped, which adds
// qreduce_sign_bias<T>() to it.
template <typename T>
__device__ inline unsigned long long qreduce_word_sum(unsigned long long word);
template <>
__device__ inline unsigned long long
qreduce_word_sum<uint8_t>(unsigned long long word) {
  // Pairs of bytes into 16-bit lanes (at most 510 each), then the four lanes
  // into the top lane by a multiply (at most 2040).
  const unsigned long long kLow = 0x00FF00FF00FF00FFull;
  unsigned long long pairs = (word & kLow) + ((word >> 8) & kLow);
  return (pairs * 0x0001000100010001ull) >> 48;
}
template <>
__device__ inline unsigned long long
qreduce_word_sum<int8_t>(unsigned long long word) {
  return qreduce_word_sum<uint8_t>(word ^ 0x8080808080808080ull);
}
template <>
__device__ inline unsigned long long
qreduce_word_sum<uint16_t>(unsigned long long word) {
  const unsigned long long kLow = 0x0000FFFF0000FFFFull;
  unsigned long long pairs = (word & kLow) + ((word >> 16) & kLow);
  return (pairs & 0xFFFFFFFFull) + (pairs >> 32);
}
template <>
__device__ inline unsigned long long
qreduce_word_sum<int16_t>(unsigned long long word) {
  return qreduce_word_sum<uint16_t>(word ^ 0x8000800080008000ull);
}

template <typename T> __device__ inline long long qreduce_sign_bias();
template <> __device__ inline long long qreduce_sign_bias<uint8_t>() {
  return 0;
}
template <> __device__ inline long long qreduce_sign_bias<int8_t>() {
  return 128;
}
template <> __device__ inline long long qreduce_sign_bias<uint16_t>() {
  return 0;
}
template <> __device__ inline long long qreduce_sign_bias<int16_t>() {
  return 32768;
}

// Short slices: a thread reduces one slice on its own. A block per slice
// would spend its time on the launch of the blocks and the tree reduction
// rather than on the few elements.
template <typename T>
__global__ void qreduce_thread_kernel(const T *__restrict__ data,
                                      T *__restrict__ output,
                                      int64_t reduce_size, int64_t inner,
                                      int64_t num_output_elements, int mean,
                                      double multiplier, int64_t input_zp,
                                      int64_t output_zp, int64_t low,
                                      int64_t high) {
  int64_t out_idx =
      static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out_idx >= num_output_elements)
    return;
  int64_t oo = out_idx / inner;
  int64_t ii = out_idx - oo * inner;
  const T *slice = data + oo * reduce_size * inner + ii;
  long long sum = 0;
  int64_t i = 0;
  if (inner == 1) {
    // A contiguous slice is read eight bytes at a time and its codes are
    // added inside the word, which takes an eighth (8-bit) or a quarter
    // (16-bit) of the loads.
    constexpr int64_t kPerWord = 8 / static_cast<int64_t>(sizeof(T));
    int64_t words = reduce_size / kPerWord;
    const unsigned char *bytes = reinterpret_cast<const unsigned char *>(slice);
    unsigned long long total = 0;
    for (int64_t w = 0; w < words; ++w) {
      unsigned long long word;
      __builtin_memcpy(&word, bytes + 8 * w, 8);
      total += qreduce_word_sum<T>(word);
    }
    i = words * kPerWord;
    // Signed codes were added with their sign bit flipped: each is off by
    // the weight of that bit.
    sum = static_cast<long long>(total) -
          static_cast<long long>(i) * qreduce_sign_bias<T>();
  }
  for (; i < reduce_size; ++i)
    sum += static_cast<long long>(slice[i * inner]);
  output[out_idx] = qreduce_code<T>(sum, reduce_size, mean, multiplier,
                                    input_zp, output_zp, low, high);
}

// Slices that one thread reads in up to this many loads take
// qreduce_thread_kernel: a longer walk takes more time than the block
// reduction it avoids. A contiguous slice is read in 8-byte words.
constexpr int64_t kQReduceThreadMaxLoads = 128;

template <typename T>
static void launch_qreduce(hipStream_t stream, const void *data, void *output,
                           int64_t reduce_size, int64_t inner_size,
                           int64_t num_output_elements, int block_size,
                           int mean, double multiplier, int64_t input_zp,
                           int64_t output_zp, int64_t low, int64_t high) {
  (void)hipGetLastError();
  const int64_t loads =
      inner_size == 1
          ? (reduce_size * static_cast<int64_t>(sizeof(T)) + 7) / 8
          : reduce_size;
  if (loads <= kQReduceThreadMaxLoads) {
    constexpr int kThreads = 256;
    hipLaunchKernelGGL(
        qreduce_thread_kernel<T>,
        dim3(static_cast<unsigned>((num_output_elements + kThreads - 1) /
                                   kThreads)),
        dim3(kThreads), 0, stream, static_cast<const T *>(data),
        static_cast<T *>(output), reduce_size, inner_size, num_output_elements,
        mean, multiplier, input_zp, output_zp, low, high);
    return;
  }
  // The largest magnitude a code of T has, and with it whether the sum of a
  // slice fits 32 bits.
  const int64_t max_code = int64_t(1) << (8 * sizeof(T));
  if (reduce_size <= INT32_MAX / max_code) {
    hipLaunchKernelGGL((qreduce_kernel<T, int32_t>),
                       dim3(static_cast<unsigned>(num_output_elements)),
                       dim3(block_size), block_size * sizeof(int32_t), stream,
                       static_cast<const T *>(data), static_cast<T *>(output),
                       reduce_size, inner_size, num_output_elements, mean,
                       multiplier, input_zp, output_zp, low, high);
    return;
  }
  hipLaunchKernelGGL((qreduce_kernel<T, long long>),
                     dim3(static_cast<unsigned>(num_output_elements)),
                     dim3(block_size), block_size * sizeof(long long), stream,
                     static_cast<const T *>(data), static_cast<T *>(output),
                     reduce_size, inner_size, num_output_elements, mean,
                     multiplier, input_zp, output_zp, low, high);
}

extern "C" int hip_reduce_qdq(void *stream, const void *data, void *output,
                           int64_t num_input_elements,
                           int64_t num_output_elements, int64_t inner_size,
                           int hip_dtype, int mean, float input_scale,
                           int64_t input_zp, float output_scale,
                           int64_t output_zp) {
  if (num_output_elements <= 0)
    return 0;
  if (inner_size <= 0)
    inner_size = 1;
  if (num_input_elements % num_output_elements != 0) {
    fprintf(stderr,
            "[custom_kernels] hip_reduce_qdq: input(%lld) not divisible by "
            "output(%lld)\n",
            (long long)num_input_elements, (long long)num_output_elements);
    return -1;
  }
  if (!(output_scale > 0.0f) || !(input_scale > 0.0f)) {
    fprintf(stderr, "[custom_kernels] hip_reduce_qdq: scales must be positive\n");
    return -1;
  }
  int64_t reduce_size = num_input_elements / num_output_elements;
  int block_size = 256;
  if (reduce_size < 256) {
    block_size = 1;
    while (block_size < reduce_size)
      block_size <<= 1;
  }
  double multiplier =
      static_cast<double>(input_scale) / static_cast<double>(output_scale);
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);

  switch (hip_dtype) {
  case HIP_DTYPE_INT8:
    launch_qreduce<int8_t>(hip_stream, data, output, reduce_size, inner_size,
                           num_output_elements, block_size, mean, multiplier,
                           input_zp, output_zp, INT8_MIN, INT8_MAX);
    break;
  case HIP_DTYPE_UINT8:
    launch_qreduce<uint8_t>(hip_stream, data, output, reduce_size, inner_size,
                            num_output_elements, block_size, mean, multiplier,
                            input_zp, output_zp, 0, UINT8_MAX);
    break;
  case HIP_DTYPE_INT16:
    launch_qreduce<int16_t>(hip_stream, data, output, reduce_size, inner_size,
                            num_output_elements, block_size, mean, multiplier,
                            input_zp, output_zp, INT16_MIN, INT16_MAX);
    break;
  case HIP_DTYPE_UINT16:
    launch_qreduce<uint16_t>(hip_stream, data, output, reduce_size, inner_size,
                             num_output_elements, block_size, mean, multiplier,
                             input_zp, output_zp, 0, UINT16_MAX);
    break;
  default:
    fprintf(stderr,
            "[custom_kernels] hip_reduce_qdq: unsupported dtype=%d "
            "(i8, ui8, i16, ui16)\n",
            hip_dtype);
    return -1;
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_reduce_qdq launch failed: %s\n",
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
