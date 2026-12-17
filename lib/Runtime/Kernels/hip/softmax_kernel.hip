/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- softmax_kernel.hip - Row-wise 2D softmax ----------------------------===//
//
// Standalone Softmax over the last dim of a flattened [rows, cols] row-major
// buffer of fp16, bf16 or fp32. Cooperative warp-shuffle reductions for max +
// sum, then an inverse-multiply. Matches ONNX Softmax semantics (`axis = -1`
// along the last dim). All arithmetic is fp32 whatever the storage type.
//
// Every kernel here reads a source and writes a distinct destination, and
// tolerates the two being the same buffer. That matters more than it looks:
// `hip.miopen.softmax` is destination-passing with separate input and output
// buffers, so a source-and-destination kernel lets the runtime softmax
// straight from one to the other. An in-place-only kernel forces the caller
// to copy input over output first, and that copy moves exactly as many bytes
// as the softmax does -- doubling the op's traffic however good the kernel is.
//
// Used by the `hip_softmax_typed` runtime entry point (lib/Runtime/real/
// activation.cpp) for `onnx.Softmax` outside fused attention paths. The
// pre-existing `softmax_inplace_kernel` in `gqa_kernel.hip` is column-wise
// over an internal layout convention specific to the GQA pipeline; using
// it for the row-wise standalone case requires the caller to launch one
// block per (head, col) pair which the existing `hip_gqa_softmax_inplace`
// launcher does NOT do — hence this distinct kernel.
//
// Numerics: exp2f(x * LOG2E) instead of expf(x) for the native HW
// instruction, fp32 accumulators, single max + single sum sweep per row.
//
// Four launch shapes, picked by width in `launch_softmax` at the bottom:
//   wave     one wavefront per row, the row in registers, 16-byte accesses,
//            no LDS and no barrier. cols == wave * {1,2,4} vectors per lane.
//   masked   one wavefront per row of any width up to wave * kMaskedMaxPerLane,
//            lanes past `cols` masked. Same shuffle-only reductions.
//   block    one block per row, up to kBlockMaxElems elements per thread in
//            registers, vector accesses. 256 threads up to kRowCols columns,
//            1024 threads up to kWideRowCols. The row is read once and
//            written once.
//   general  one block per row, three strided passes over memory. Any cols.
//   strided  softmax along a middle axis of an [outer, axis_len, inner]
//            buffer: the axis in registers when it is short, else split
//            across a block's threads with an online max and sum. See the
//            section "Middle axis" below.
// This is the usual three-tier row-softmax design (warp per row, block per
// row with the row cached, uncached fallback), as in OneFlow's softmax.cuh
// and PyTorch's SoftMax.cu.
// LDS use for the block-per-row shapes is
// `softmax_smem_floats(num_waves) * sizeof(float)` per block.
//
//===----------------------------------------------------------------------===//

#include <type_traits>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include <atomic>
#include <climits>
#include <cstdint>
#include <initializer_list>

// Pulls in the HIP_KERNEL_API (dllexport) declarations of the entry points so
// this TU exports them from the per-arch SHARED kernel DLL (the native
// artifact link resolves them via the import lib).
#include "hip_custom_kernels.h"
#include "hip_arch_compat.h"
#include "hip_qdq_io.h"

#ifndef LOG2E
#define LOG2E 1.44269504088896340736f
#endif

// Wavefronts per block for the wave-per-row kernels: one row each.
static constexpr int kWavesPerBlock = 8;

// Masked wave kernel: up to kMaxWaveElems values per lane, for rows of at most
// kMaskedMaxPerLane * wave columns. Wider rows go to a block per row. A wavefront
// per row packs eight rows into one block with no LDS and no barrier, which
// wins by 25-45% on rows of up to 64 columns and ties at 96. Beyond that a
// block with 8- or 16-byte vector loads is 5-20% faster than the masked
// kernel's element-sized loads, so the limit is three values per lane
// (measured on gfx1151, fp16 and fp32, 65536 rows).
static constexpr int kMaxWaveElems = 4;
static constexpr int kMaskedMaxPerLane = 3;

// Largest per-thread element count of the block kernel. 32 fp32 values per
// thread stay well clear of a register spill at either block size.
static constexpr int kBlockMaxElems = 32;

// Block per row: up to 256 threads for rows up to kRowCols, 1024 threads up to
// kWideRowCols. The block reductions fold one wave of per-wave partials, so a
// block may hold at most one wave's worth of waves: 1024 threads is 32 waves on
// a 32-lane wave and 16 on a 64-lane wave, within the limit on both.
static constexpr int kMaxThreads = 256;
static constexpr int kWideRowThreads = 1024;
static constexpr int kRowCols = kMaxThreads * kBlockMaxElems;
static constexpr int kWideRowCols = kWideRowThreads * kBlockMaxElems;

namespace {

// Element I/O: fp32 conversion for the float types, dequantize / quantize for
// the integer types of the quantized form (hip_qdq_io.h).
template <typename T> using SoftmaxIO = HipKernelIo<T>;
template <typename T> using SoftmaxIOParams = typename HipKernelIo<T>::Params;

// Plain integer storage for one vector access of a given byte width, so a
// load or store compiles to a single global_load/store of that width.
template <int BYTES> struct RawVec;
template <> struct RawVec<16> { using type = uint4; };
template <> struct RawVec<8> { using type = uint2; };
template <> struct RawVec<4> { using type = uint32_t; };
template <> struct RawVec<2> { using type = uint16_t; };
template <> struct RawVec<1> { using type = uint8_t; };

__device__ inline float warp_reduce_max_f(float v) {
  for (int off = HIPDNN_WAVE_SIZE / 2; off > 0; off /= 2)
    v = fmaxf(v, __shfl_xor(v, off));
  return v;
}

__device__ inline float warp_reduce_sum_f(float v) {
  for (int off = HIPDNN_WAVE_SIZE / 2; off > 0; off /= 2)
    v += __shfl_xor(v, off);
  return v;
}

// Block-wide reductions through LDS, for the kernels whose rows span more than
// one wavefront.
//
// `slot` is the cell the result is broadcast through, and callers must give
// each reduction in a kernel its own. Broadcasting through smem[0] instead --
// which is the obvious thing to do, since the per-wave partials are dead by
// then -- races: after the barrier that publishes the broadcast, a fast wave
// can store its next partial into smem[0] before a slow wave has read the
// previous result out of it. The window is short enough that a kernel doing
// global memory work between the two reductions usually survives it, and short
// enough that one holding its row in registers does not.
__device__ inline float block_reduce_max_f(float v, float* smem, int tid,
                                             int num_waves, int slot) {
  v = warp_reduce_max_f(v);
  if (tid % HIPDNN_WAVE_SIZE == 0)
    smem[tid / HIPDNN_WAVE_SIZE] = v;
  __syncthreads();
  if (tid < HIPDNN_WAVE_SIZE) {
    float t = (tid < num_waves) ? smem[tid] : -INFINITY;
    t = warp_reduce_max_f(t);
    if (tid == 0)
      smem[slot] = t;
  }
  __syncthreads();
  return smem[slot];
}

__device__ inline float block_reduce_sum_f(float v, float* smem, int tid,
                                             int num_waves, int slot) {
  v = warp_reduce_sum_f(v);
  if (tid % HIPDNN_WAVE_SIZE == 0)
    smem[tid / HIPDNN_WAVE_SIZE] = v;
  __syncthreads();
  if (tid < HIPDNN_WAVE_SIZE) {
    float t = (tid < num_waves) ? smem[tid] : 0.0f;
    t = warp_reduce_sum_f(t);
    if (tid == 0)
      smem[slot] = t;
  }
  __syncthreads();
  return smem[slot];
}

// LDS cells a block-per-row kernel needs: one partial per wave, plus a
// dedicated broadcast cell for each of the two reductions.
__device__ __host__ inline int softmax_smem_floats(int num_waves) {
  return num_waves + 2;
}

// The output of one element: its exponent times the inverse sum, or for a log
// softmax (input - max) - log sum. A log softmax keeps x - max and not
// the exponent, so a probability too small for the storage type still gives
// its finite logarithm.
template <bool LOG>
__device__ inline float softmax_out(float value, float inv, float row_max,
                                    float log_sum) {
  // The maximum is subtracted first: adding log(sum) to a large maximum
  // would round it away.
  if constexpr (LOG)
    return (value - row_max) - log_sum;
  else
    return value * inv;
}

// --- Register-cached variants ------------------------------------------
//
// The general kernel below re-reads the row from memory in each of its three
// passes because the value it needs is not kept anywhere. When a thread owns a
// fixed slice of the row, that value fits in a register and the row only has
// to be read once and written once. The variants below exploit that; they
// differ in how a row is divided among threads.

// One wavefront per row, `ELEMS` elements per lane held in registers. Valid
// when `cols == wave * ELEMS` and ELEMS is a multiple of the 16-byte vector
// width, which is the shape every windowed-attention softmax has.
//
// Two things change against the block-per-row form. The row is read and
// written in 16-byte transactions rather than element-sized ones, so a wave
// moves a full set of cache lines per memory instruction instead of a
// fraction of one. And because a row never spans more than one wavefront,
// both reductions are pure `__shfl_xor` -- the kernel needs no LDS and no
// `__syncthreads` at all.
//
// Lane vectors are strided by the wave size rather than packed per lane so
// that every individual load remains coalesced across the wave when ELEMS
// spans more than one vector.
template <typename T, int ELEMS, bool LOG>
__global__ void softmax_row_2d_wave_kernel(const T* in, T* out, int rows,
                                           int cols, SoftmaxIOParams<T> io) {
  constexpr int kVecElems = 16 / sizeof(T);
  constexpr int kVecs = ELEMS / kVecElems;
  static_assert(ELEMS % kVecElems == 0, "ELEMS must fill whole vectors");

  const int lane = threadIdx.x % HIPDNN_WAVE_SIZE;
  const int wave = threadIdx.x / HIPDNN_WAVE_SIZE;
  const int row = blockIdx.x * (int)(blockDim.x / HIPDNN_WAVE_SIZE) + wave;
  if (row >= rows)
    return;
  const uint4* in_vec =
      reinterpret_cast<const uint4*>(in + (size_t)row * cols);
  uint4* out_vec = reinterpret_cast<uint4*>(out + (size_t)row * cols);

  float x[ELEMS];
  float local_max = -INFINITY;
#pragma unroll
  for (int v = 0; v < kVecs; ++v) {
    const uint4 raw = in_vec[lane + v * HIPDNN_WAVE_SIZE];
    const T* h = reinterpret_cast<const T*>(&raw);
#pragma unroll
    for (int e = 0; e < kVecElems; ++e) {
      const float val = SoftmaxIO<T>::load(h[e], io);
      x[v * kVecElems + e] = val;
      local_max = fmaxf(local_max, val);
    }
  }
  const float row_max = warp_reduce_max_f(local_max);

  float local_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < ELEMS; ++i) {
    const float e = exp2f((x[i] - row_max) * LOG2E);
    if constexpr (!LOG)
      x[i] = e;
    local_sum += e;
  }
  const float sum = warp_reduce_sum_f(local_sum);
  const float inv = 1.0f / sum;
  const float log_sum = logf(sum);

#pragma unroll
  for (int v = 0; v < kVecs; ++v) {
    uint4 raw;
    T* h = reinterpret_cast<T*>(&raw);
#pragma unroll
    for (int e = 0; e < kVecElems; ++e)
      h[e] = SoftmaxIO<T>::store(
          softmax_out<LOG>(x[v * kVecElems + e], inv, row_max, log_sum), io);
    out_vec[lane + v * HIPDNN_WAVE_SIZE] = raw;
  }
}

// One wavefront per row of any width up to `wave * ELEMS`, several rows per
// block. Element `lane + i * wave` lives in lane `lane`, so every load stays
// coalesced across the wave; lanes past `cols` are masked. Both reductions are
// shuffles, so a short row never pays for LDS or a barrier.
//
// Rows per block come from `blockDim.x / HIPDNN_WAVE_SIZE`, never from the
// launcher's constant. The host sizes the block from the device's wave size
// and the device code divides by the same value, so the two agree on any
// wave size. A row index taken from a fixed rows-per-block would stride past
// the rows a narrower block covers and leave them unwritten.
template <typename T, int ELEMS, bool LOG>
__global__ __launch_bounds__(kWavesPerBlock *HIPDNN_WAVE_SIZE) void
softmax_row_2d_masked_wave_kernel(const T* in, T* out, int rows, int cols,
                                  SoftmaxIOParams<T> io) {
  const int lane = threadIdx.x % HIPDNN_WAVE_SIZE;
  const int row = blockIdx.x * (int)(blockDim.x / HIPDNN_WAVE_SIZE) +
                  threadIdx.x / HIPDNN_WAVE_SIZE;
  if (row >= rows)
    return;
  const T* in_row = in + (size_t)row * cols;
  T* out_row = out + (size_t)row * cols;

  float x[ELEMS];
  float local_max = -INFINITY;
#pragma unroll
  for (int i = 0; i < ELEMS; ++i) {
    const int j = lane + i * HIPDNN_WAVE_SIZE;
    x[i] = (j < cols) ? SoftmaxIO<T>::load(in_row[j], io) : -INFINITY;
    local_max = fmaxf(local_max, x[i]);
  }
  const float row_max = warp_reduce_max_f(local_max);

  float local_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < ELEMS; ++i) {
    const int j = lane + i * HIPDNN_WAVE_SIZE;
    const float e = (j < cols) ? exp2f((x[i] - row_max) * LOG2E) : 0.0f;
    if constexpr (!LOG)
      x[i] = e;
    local_sum += e;
  }
  const float sum = warp_reduce_sum_f(local_sum);
  const float inv = 1.0f / sum;
  const float log_sum = logf(sum);

#pragma unroll
  for (int i = 0; i < ELEMS; ++i) {
    const int j = lane + i * HIPDNN_WAVE_SIZE;
    if (j < cols)
      out_row[j] = SoftmaxIO<T>::store(softmax_out<LOG>(x[i], inv, row_max, log_sum), io);
  }
}

// One block per row, up to `ELEMS` elements per thread held in fp32
// registers, moved in `VEC`-element vectors. Valid when
// `blockDim.x * ELEMS >= cols`, `cols % VEC == 0` and both buffers are
// aligned to the vector width; the launcher picks the widest such VEC.
// `MAXT` is the largest block the launcher uses with this instantiation: it
// sets `__launch_bounds__`, so the 1024-thread tier compiles to a register
// budget that fits.
//
// This is the long-row counterpart of the wave kernel: a row too wide for one
// wavefront is still read once and written once, where the general kernel
// reads it three times and writes it twice. Thread `tid` owns vectors
// `tid + k * blockDim.x`, so each vector access is coalesced across the
// block. All loads are issued before the first reduction so the memory
// system sees every request of the row at once.
//
// A thread writes back exactly the vectors it read, after both reductions,
// so the source-aliases-destination case needs no extra barrier.
template <typename T, int MAXT, int ELEMS, int VEC, bool LOG>
__global__ void __launch_bounds__(MAXT)
    softmax_row_2d_block_kernel(const T* in, T* out, int rows, int cols,
                                SoftmaxIOParams<T> io) {
  static_assert(ELEMS % VEC == 0, "ELEMS must fill whole vectors");
  constexpr int kVecs = ELEMS / VEC;
  using Raw = typename RawVec<VEC * sizeof(T)>::type;

  const int row = blockIdx.x;
  if (row >= rows)
    return;
  const Raw* in_vec = reinterpret_cast<const Raw*>(in + (size_t)row * cols);
  Raw* out_vec = reinterpret_cast<Raw*>(out + (size_t)row * cols);

  const int tid = threadIdx.x;
  const int num_waves = blockDim.x / HIPDNN_WAVE_SIZE;
  const int row_vecs = cols / VEC;

  extern __shared__ float smem[];

  float x[ELEMS];
  float local_max = -INFINITY;
#pragma unroll
  for (int k = 0; k < kVecs; ++k) {
    const int v = tid + k * (int)blockDim.x;
    if (v < row_vecs) {
      const Raw raw = in_vec[v];
      const T* h = reinterpret_cast<const T*>(&raw);
#pragma unroll
      for (int e = 0; e < VEC; ++e) {
        const float val = SoftmaxIO<T>::load(h[e], io);
        x[k * VEC + e] = val;
        local_max = fmaxf(local_max, val);
      }
    } else {
#pragma unroll
      for (int e = 0; e < VEC; ++e)
        x[k * VEC + e] = -INFINITY;
    }
  }
  const float row_max =
      block_reduce_max_f(local_max, smem, tid, num_waves, num_waves);

  // Padding slots hold -inf, and exp2f(-inf) == 0, so they add nothing.
  float local_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < ELEMS; ++i) {
    const float e = exp2f((x[i] - row_max) * LOG2E);
    if constexpr (!LOG)
      x[i] = e;
    local_sum += e;
  }
  const float sum =
      block_reduce_sum_f(local_sum, smem, tid, num_waves, num_waves + 1);
  const float inv = 1.0f / sum;
  const float log_sum = logf(sum);

#pragma unroll
  for (int k = 0; k < kVecs; ++k) {
    const int v = tid + k * (int)blockDim.x;
    if (v < row_vecs) {
      Raw raw;
      T* h = reinterpret_cast<T*>(&raw);
#pragma unroll
      for (int e = 0; e < VEC; ++e)
        h[e] = SoftmaxIO<T>::store(softmax_out<LOG>(x[k * VEC + e], inv, row_max, log_sum), io);
      out_vec[v] = raw;
    }
  }
}

// The fallback for rows too long to cache in registers. Three passes read the
// row; only the third writes. It recomputes each exponent from the input
// rather than reading back a stored one, which would round it to T (fp16 or
// bf16) before the normalization. A thread there reads each element just
// before it writes it, under the same `tid`-strided loop, so no thread reads
// another thread's slice, which is what makes the source-aliases-destination
// case correct without a barrier beyond the ones the reductions impose.
template <typename T, bool LOG>
__global__ void softmax_row_2d_general_kernel(const T* in, T* out, int rows,
                                              int cols, SoftmaxIOParams<T> io) {
  const int row = blockIdx.x;
  if (row >= rows)
    return;
  const T* in_row = in + (size_t)row * cols;
  T* out_row = out + (size_t)row * cols;

  const int tid = threadIdx.x;
  const int num_waves = blockDim.x / HIPDNN_WAVE_SIZE;

  extern __shared__ float smem[];

  // Pass 1: row max.
  float local_max = -INFINITY;
  for (int j = tid; j < cols; j += blockDim.x)
    local_max = fmaxf(local_max, SoftmaxIO<T>::load(in_row[j], io));
  const float row_max =
      block_reduce_max_f(local_max, smem, tid, num_waves, num_waves);

  // Pass 2: sum of exp2f.
  float local_sum = 0.0f;
  for (int j = tid; j < cols; j += blockDim.x)
    local_sum += exp2f((SoftmaxIO<T>::load(in_row[j], io) - row_max) * LOG2E);
  const float sum =
      block_reduce_sum_f(local_sum, smem, tid, num_waves, num_waves + 1);
  const float inv = 1.0f / sum;
  const float log_sum = logf(sum);

  // Pass 3: exp2f again (or the input), normalize, store.
  for (int j = tid; j < cols; j += blockDim.x) {
    const float val = SoftmaxIO<T>::load(in_row[j], io);
    out_row[j] = SoftmaxIO<T>::store(softmax_out<LOG>(
        LOG ? val : exp2f((val - row_max) * LOG2E), inv, row_max, log_sum), io);
  }
}

// The general kernel's three passes for a row too long to cache, over
// `VEC`-element vectors with a `MAXT`-thread block. Each pass keeps `kInFlight`
// vector loads of a thread in flight, so a decode-sized call (one row of a
// vocabulary) is not bound by one load's latency per step. The aliasing
// argument of the general kernel holds: a thread reads in pass 3 exactly the
// vectors it then writes.
template <typename T, int MAXT, int VEC, bool LOG>
__global__ void __launch_bounds__(MAXT)
    softmax_row_2d_long_kernel(const T* in, T* out, int rows, int cols,
                               SoftmaxIOParams<T> io) {
  constexpr int kInFlight = 4;
  using Raw = typename RawVec<VEC * sizeof(T)>::type;
  const int row = blockIdx.x;
  if (row >= rows)
    return;
  const Raw* in_vec = reinterpret_cast<const Raw*>(in + (size_t)row * cols);
  Raw* out_vec = reinterpret_cast<Raw*>(out + (size_t)row * cols);
  const int tid = threadIdx.x;
  const int threads = blockDim.x;
  const int num_waves = threads / HIPDNN_WAVE_SIZE;
  const int row_vecs = cols / VEC;

  extern __shared__ float smem[];

  float local_max = -INFINITY;
  for (int v0 = tid; v0 < row_vecs; v0 += kInFlight * threads) {
    Raw raw[kInFlight];
#pragma unroll
    for (int k = 0; k < kInFlight; ++k) {
      const int v = v0 + k * threads;
      if (v < row_vecs)
        raw[k] = in_vec[v];
    }
#pragma unroll
    for (int k = 0; k < kInFlight; ++k) {
      if (v0 + k * threads < row_vecs) {
        const T* h = reinterpret_cast<const T*>(&raw[k]);
#pragma unroll
        for (int e = 0; e < VEC; ++e)
          local_max = fmaxf(local_max, SoftmaxIO<T>::load(h[e], io));
      }
    }
  }
  const float row_max =
      block_reduce_max_f(local_max, smem, tid, num_waves, num_waves);

  float local_sum = 0.0f;
  for (int v0 = tid; v0 < row_vecs; v0 += kInFlight * threads) {
    Raw raw[kInFlight];
#pragma unroll
    for (int k = 0; k < kInFlight; ++k) {
      const int v = v0 + k * threads;
      if (v < row_vecs)
        raw[k] = in_vec[v];
    }
#pragma unroll
    for (int k = 0; k < kInFlight; ++k) {
      if (v0 + k * threads < row_vecs) {
        const T* h = reinterpret_cast<const T*>(&raw[k]);
#pragma unroll
        for (int e = 0; e < VEC; ++e)
          local_sum += exp2f((SoftmaxIO<T>::load(h[e], io) - row_max) * LOG2E);
      }
    }
  }
  const float sum =
      block_reduce_sum_f(local_sum, smem, tid, num_waves, num_waves + 1);
  const float inv = 1.0f / sum;
  const float log_sum = logf(sum);

  for (int v0 = tid; v0 < row_vecs; v0 += kInFlight * threads) {
    Raw raw[kInFlight];
#pragma unroll
    for (int k = 0; k < kInFlight; ++k) {
      const int v = v0 + k * threads;
      if (v < row_vecs)
        raw[k] = in_vec[v];
    }
#pragma unroll
    for (int k = 0; k < kInFlight; ++k) {
      const int v = v0 + k * threads;
      if (v < row_vecs) {
        T* h = reinterpret_cast<T*>(&raw[k]);
#pragma unroll
        for (int e = 0; e < VEC; ++e) {
          const float val = SoftmaxIO<T>::load(h[e], io);
          h[e] = SoftmaxIO<T>::store(softmax_out<LOG>(
              LOG ? val : exp2f((val - row_max) * LOG2E), inv, row_max, log_sum), io);
        }
        out_vec[v] = raw[k];
      }
    }
  }
}

// --- Host dispatch ------------------------------------------------------

size_t smem_bytes_for(int threads, int wave) {
  return static_cast<size_t>(softmax_smem_floats(threads / wave)) *
         sizeof(float);
}

template <typename T, int ELEMS, bool LOG>
int launch_wave(hipStream_t stream, const T* in, T* out, int rows, int cols,
                int wave, SoftmaxIOParams<T> io) {
  const int grid = (rows + kWavesPerBlock - 1) / kWavesPerBlock;
  softmax_row_2d_wave_kernel<T, ELEMS, LOG>
      <<<grid, kWavesPerBlock * wave, 0, stream>>>(in, out, rows, cols, io);
  return hipGetLastError();
}

// Smallest power of two >= n, for picking a register-array bucket.
int softmax_pow2_ceil(int n) {
  int p = 1;
  while (p < n)
    p *= 2;
  return p;
}

// Masked wave: the smallest power-of-two number of elements per lane that
// covers the row. The block holds kWavesPerBlock wavefronts of the device's
// wave size, and the grid covers `rows` at that many rows per block.
template <typename T, bool LOG>
int launch_masked_wave(hipStream_t stream, const T* in, T* out, int rows,
                       int cols, int wave, SoftmaxIOParams<T> io) {
  const int grid = 1 + (rows - 1) / kWavesPerBlock;
  const int block = kWavesPerBlock * wave;
  switch (softmax_pow2_ceil((cols + wave - 1) / wave)) {
  case 1:
    softmax_row_2d_masked_wave_kernel<T, 1, LOG>
        <<<grid, block, 0, stream>>>(in, out, rows, cols, io);
    break;
  case 2:
    softmax_row_2d_masked_wave_kernel<T, 2, LOG>
        <<<grid, block, 0, stream>>>(in, out, rows, cols, io);
    break;
  default:
    softmax_row_2d_masked_wave_kernel<T, kMaxWaveElems, LOG>
        <<<grid, block, 0, stream>>>(in, out, rows, cols, io);
    break;
  }
  return hipGetLastError();
}

template <typename T, int MAXT, int ELEMS, int VEC, bool LOG>
int launch_block(hipStream_t stream, const T* in, T* out, int rows, int cols,
                 int threads, int wave, SoftmaxIOParams<T> io) {
  softmax_row_2d_block_kernel<T, MAXT, ELEMS, VEC, LOG>
      <<<rows, threads, smem_bytes_for(threads, wave), stream>>>(in, out, rows,
                                                                 cols, io);
  return hipGetLastError();
}

template <typename T, int MAXT, int ELEMS, bool LOG>
int launch_block_vec(hipStream_t stream, const T* in, T* out, int rows,
                     int cols, int threads, int wave, int vec_bytes,
                     SoftmaxIOParams<T> io) {
  // A one-byte element type has more elements in a 16-byte vector than the
  // smallest ELEMS; the vector is then ELEMS elements, which divides it.
  constexpr int kVec16 = 16 / sizeof(T) < ELEMS ? 16 / sizeof(T) : ELEMS;
  constexpr int kVec8 = 8 / sizeof(T) < ELEMS ? 8 / sizeof(T) : ELEMS;
  switch (vec_bytes) {
  case 16:
    return launch_block<T, MAXT, ELEMS, kVec16, LOG>(stream, in, out, rows,
                                                     cols, threads, wave, io);
  case 8:
    return launch_block<T, MAXT, ELEMS, kVec8, LOG>(stream, in, out, rows,
                                                    cols, threads, wave, io);
  default:
    return launch_block<T, MAXT, ELEMS, 1, LOG>(stream, in, out, rows, cols,
                                                threads, wave, io);
  }
}

// Widest access, in bytes, that divides the row and is aligned in both
// buffers. The row stride is cols * sizeof(T), so every row start is aligned
// as soon as the first one is. 8 bytes is kept next to 16 because a common
// attention width (1500) is a multiple of 4 halves but not of 8.
int pick_vec_bytes(const void* in, const void* out, int cols, int elem_bytes) {
  const uintptr_t addr_bits = reinterpret_cast<uintptr_t>(in) |
                              reinterpret_cast<uintptr_t>(out);
  const int64_t row_bytes = static_cast<int64_t>(cols) * elem_bytes;
  for (int bytes : {16, 8}) {
    if (bytes > elem_bytes && row_bytes % bytes == 0 &&
        addr_bits % bytes == 0)
      return bytes;
  }
  return elem_bytes;
}

template <typename T, bool LOG>
int launch_softmax(void* stream_ptr, const void* input, void* output, int rows,
                   int cols, SoftmaxIOParams<T> io = {}) {
  if (rows == 0 || cols == 0)
    return 0;
  // The fallback kernel steps its int column index by the block size, so a
  // width within one block of INT_MAX would overflow it.
  if (!input || !output || rows < 0 || cols < 0 ||
      cols > INT_MAX - kMaxThreads)
    return -1;
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  (void)hipGetLastError();

  const T* in = static_cast<const T*>(input);
  T* out = static_cast<T*>(output);
  const int wave = hipdnn_device_wave_size();

  // The kernels that keep a row in registers are most of this file's code,
  // once per element type. A type that is rare as a softmax operand (16-bit
  // codes, a bf16 log softmax) takes the three-pass kernels at every width
  // instead of a set of its own.
  constexpr bool kRowInRegisters =
      !std::is_same_v<T, int16_t> && !std::is_same_v<T, uint16_t> &&
      !(LOG && std::is_same_v<T, __hip_bfloat16>);
  if constexpr (kRowInRegisters) {
    // Wave-per-row when the row is exactly one wavefront wide at one, two or
    // four 16-byte vectors per lane and both buffers are 16-byte aligned; the
    // row stride is then a multiple of 16 bytes on its own.
    constexpr int kVecElems = 16 / sizeof(T);
    if ((reinterpret_cast<uintptr_t>(in) % 16) == 0 &&
        (reinterpret_cast<uintptr_t>(out) % 16) == 0) {
      if (cols == wave * kVecElems)
        return launch_wave<T, kVecElems, LOG>(stream, in, out, rows, cols, wave,
                                              io);
      if (cols == wave * kVecElems * 2)
        return launch_wave<T, kVecElems * 2, LOG>(stream, in, out, rows, cols,
                                                  wave, io);
      // Four vectors of one-byte elements are more values than a lane keeps
      // in registers; that width takes a block per row below.
      if (kVecElems * 4 <= kBlockMaxElems && cols == wave * kVecElems * 4)
        return launch_wave<T,
                           kVecElems * 4 <= kBlockMaxElems ? kVecElems * 4
                                                           : kVecElems,
                           LOG>(stream, in, out, rows, cols, wave, io);
    }

    // One wavefront per row for a row of at most kMaskedMaxPerLane values per lane,
    // with the lanes past `cols` masked.
    if (cols <= wave * kMaskedMaxPerLane)
      return launch_masked_wave<T, LOG>(stream, in, out, rows, cols, wave, io);

    // Row in registers: the fewest elements per thread, then the smallest block,
    // that covers the row. A row wider than kRowCols takes the 1024-thread
    // block.
    if (cols <= kWideRowCols) {
      const int vec_bytes =
          pick_vec_bytes(in, out, cols, static_cast<int>(sizeof(T)));
      if (cols <= kRowCols) {
        for (int elems : {8, 16, kBlockMaxElems}) {
          for (int t = wave; t <= kMaxThreads; t *= 2) {
            if (t * elems < cols)
              continue;
            switch (elems) {
            case 8:
              return launch_block_vec<T, kMaxThreads, 8, LOG>(
                  stream, in, out, rows, cols, t, wave, vec_bytes, io);
            case 16:
              return launch_block_vec<T, kMaxThreads, 16, LOG>(
                  stream, in, out, rows, cols, t, wave, vec_bytes, io);
            default:
              return launch_block_vec<T, kMaxThreads, kBlockMaxElems, LOG>(
                  stream, in, out, rows, cols, t, wave, vec_bytes, io);
            }
          }
        }
      } else if (cols <= kWideRowThreads * 16) {
        return launch_block_vec<T, kWideRowThreads, 16, LOG>(
            stream, in, out, rows, cols, kWideRowThreads, wave, vec_bytes, io);
      } else {
        return launch_block_vec<T, kWideRowThreads, kBlockMaxElems, LOG>(
            stream, in, out, rows, cols, kWideRowThreads, wave, vec_bytes, io);
      }
    }
  } else if (cols <= kRowCols) {
    softmax_row_2d_general_kernel<T, LOG>
        <<<rows, kMaxThreads, smem_bytes_for(kMaxThreads, wave), stream>>>(
            in, out, rows, cols, io);
    return hipGetLastError();
  }

  // Longer rows: three passes with the 1024-thread block and vector loads.
  // The 256-thread scalar kernel took 85 us on one 65536-wide fp16 row
  // (gfx1151), against 4.4 us for a 32768-wide row in registers.
  if (cols <= INT_MAX - kWideRowThreads * 16) {
    const int vec_bytes =
        pick_vec_bytes(in, out, cols, static_cast<int>(sizeof(T)));
    const size_t smem = smem_bytes_for(kWideRowThreads, wave);
    auto go = [&](auto kernel) {
      kernel<<<rows, kWideRowThreads, smem, stream>>>(in, out, rows, cols, io);
      return hipGetLastError();
    };
    switch (vec_bytes) {
    case 16:
      return go(softmax_row_2d_long_kernel<T, kWideRowThreads, 16 / sizeof(T), LOG>);
    case 8:
      return go(softmax_row_2d_long_kernel<T, kWideRowThreads, 8 / sizeof(T), LOG>);
    default:
      return go(softmax_row_2d_long_kernel<T, kWideRowThreads, 1, LOG>);
    }
  }

  softmax_row_2d_general_kernel<T, LOG>
      <<<rows, kMaxThreads, smem_bytes_for(kMaxThreads, wave), stream>>>(
          in, out, rows, cols, io);
  return hipGetLastError();
}

// --- Middle axis --------------------------------------------------------
//
// Softmax over an axis that is not the last one. The input is a contiguous
// [outer, axis_len, inner] buffer, so the values of one group (fixed outer
// and inner index) sit `inner` elements apart. Lanes of a wavefront always
// take consecutive inner indices, so every access across a wave is
// contiguous. Two launch shapes, picked in `launch_softmax_strided`:
//   register  one thread per VEC adjacent groups, for axis_len up to
//             kStridedRegMaxAxis. The groups stay in registers: one read, one
//             exp and one write per value, with VEC-wide vector accesses.
//   split     one block per (outer, tile of up to 32 lanes of VEC inner
//             indices), with the axis divided between the block's rows of
//             threads. One pass keeps an online max and rescaled sum per
//             thread, an LDS tree combines them, and a second pass normalizes
//             and stores. Any shape, and the one with enough threads when
//             outer * inner is small.
// The contiguous case (inner == 1) goes to the row kernels. A group is read
// and written by one block only, and the block reads every value before it
// writes it, so an in-place call is safe. The register kernel's read and the
// split kernel's second read are the last reads of the input; for a large
// input they are non-temporal (see kStridedStreamBytes).

// Largest axis the register kernel holds, and its per-thread budget of fp32
// values (AMAX * VEC). 128 values keep the kernel clear of a spill.
static constexpr int kStridedRegMaxAxis = 64;
static constexpr int kStridedRegValues = 128;

// Input size from which the last read of each input value is non-temporal.
// Once input and output together overflow the last-level cache, streaming the
// input leaves the cache to the output, which the next op reads. With the
// input freshly written by a producer and the output read by a consumer, this
// cut softmax plus consumer time by 25-45% from 22 MB of input up, and cost
// up to 2x at 12-17 MB, where normal loads still hit the cache (measured on
// gfx1151, 32 MB last-level cache).
static constexpr int64_t kStridedStreamBytes = 20ll << 20;

// The RawVec widths as clang vector types, which the non-temporal builtins
// accept.
typedef unsigned int StreamU32x4 __attribute__((ext_vector_type(4)));
typedef unsigned int StreamU32x2 __attribute__((ext_vector_type(2)));
template <int BYTES> struct StreamVec;
template <> struct StreamVec<16> { using type = StreamU32x4; };
template <> struct StreamVec<8> { using type = StreamU32x2; };
template <> struct StreamVec<4> { using type = unsigned int; };
template <> struct StreamVec<2> { using type = unsigned short; };

template <bool STREAM, typename V> __device__ inline V load_vec(const V* p) {
  if constexpr (STREAM)
    return __builtin_nontemporal_load(p);
  else
    return *p;
}

template <typename T, int AMAX, int VEC, bool STREAM>
__global__ void __launch_bounds__(kMaxThreads)
    softmax_strided_reg_kernel(const T* in, T* out, int64_t threads,
                               int axis_len, int64_t inner_vecs) {
  using Raw = typename StreamVec<VEC * sizeof(T)>::type;
  const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (g >= threads)
    return;
  const int64_t o = g / inner_vecs;
  const int64_t first = o * axis_len * inner_vecs + (g - o * inner_vecs);
  const Raw* src = reinterpret_cast<const Raw*>(in) + first;
  Raw* dst = reinterpret_cast<Raw*>(out) + first;

  // All loads are issued before any value is used, so they overlap.
  Raw raw[AMAX];
#pragma unroll
  for (int a = 0; a < AMAX; ++a)
    if (a < axis_len)
      raw[a] = load_vec<STREAM>(src + a * inner_vecs);

  float x[AMAX][VEC];
  float m[VEC], s[VEC];
#pragma unroll
  for (int e = 0; e < VEC; ++e) {
    m[e] = -INFINITY;
    s[e] = 0.0f;
  }
#pragma unroll
  for (int a = 0; a < AMAX; ++a) {
    if (a < axis_len) {
      const T* v = reinterpret_cast<const T*>(&raw[a]);
#pragma unroll
      for (int e = 0; e < VEC; ++e) {
        x[a][e] = SoftmaxIO<T>::load(v[e], SoftmaxIOParams<T>{});
        m[e] = fmaxf(m[e], x[a][e]);
      }
    }
  }
#pragma unroll
  for (int a = 0; a < AMAX; ++a) {
    if (a < axis_len) {
#pragma unroll
      for (int e = 0; e < VEC; ++e) {
        x[a][e] = exp2f((x[a][e] - m[e]) * LOG2E);
        s[e] += x[a][e];
      }
    }
  }
#pragma unroll
  for (int e = 0; e < VEC; ++e)
    s[e] = 1.0f / s[e];
#pragma unroll
  for (int a = 0; a < AMAX; ++a) {
    if (a < axis_len) {
      Raw r;
      T* v = reinterpret_cast<T*>(&r);
#pragma unroll
      for (int e = 0; e < VEC; ++e)
        v[e] = SoftmaxIO<T>::store(x[a][e] * s[e], SoftmaxIOParams<T>{});
      dst[a * inner_vecs] = r;
    }
  }
}

template <typename T, int AMAX, int VEC>
int launch_strided_reg_vec(hipStream_t stream, const void* in, void* out,
                           int64_t outer, int axis_len, int64_t inner,
                           bool stream_in) {
  const int64_t inner_vecs = inner / VEC;
  const int64_t threads = outer * inner_vecs;
  const int64_t grid = (threads + kMaxThreads - 1) / kMaxThreads;
  if (grid > INT_MAX)
    return -1;
  (void)hipGetLastError();
  auto kernel = stream_in ? softmax_strided_reg_kernel<T, AMAX, VEC, true>
                          : softmax_strided_reg_kernel<T, AMAX, VEC, false>;
  kernel<<<static_cast<unsigned int>(grid), kMaxThreads, 0, stream>>>(
      static_cast<const T*>(in), static_cast<T*>(out), threads, axis_len,
      inner_vecs);
  return hipGetLastError();
}

// AMAX of the register kernel for an axis: the next of 4, 8, 16, 32, 64.
inline int strided_reg_amax(int axis_len) {
  int amax = 4;
  while (amax < axis_len)
    amax *= 2;
  return amax;
}

template <typename T, int AMAX>
int launch_strided_reg_amax(hipStream_t stream, const void* in, void* out,
                            int64_t outer, int axis_len, int64_t inner,
                            int vec, bool stream_in) {
  constexpr int kVecMax =
      (int)(16 / sizeof(T)) < kStridedRegValues / AMAX
          ? (int)(16 / sizeof(T))
          : kStridedRegValues / AMAX;
  if constexpr (kVecMax >= 8)
    if (vec >= 8)
      return launch_strided_reg_vec<T, AMAX, 8>(stream, in, out, outer,
                                                axis_len, inner, stream_in);
  if constexpr (kVecMax >= 4)
    if (vec >= 4)
      return launch_strided_reg_vec<T, AMAX, 4>(stream, in, out, outer,
                                                axis_len, inner, stream_in);
  if constexpr (kVecMax >= 2)
    if (vec >= 2)
      return launch_strided_reg_vec<T, AMAX, 2>(stream, in, out, outer,
                                                axis_len, inner, stream_in);
  return launch_strided_reg_vec<T, AMAX, 1>(stream, in, out, outer, axis_len,
                                            inner, stream_in);
}

// Widest vector, in elements, of at most `max_vec` that divides `inner` and is
// aligned in both buffers. Every group start is then aligned because the axis
// stride is a multiple of the vector.
template <typename T>
int strided_vec(const void* in, const void* out, int64_t inner, int max_vec) {
  const uintptr_t addr_bits = reinterpret_cast<uintptr_t>(in) |
                              reinterpret_cast<uintptr_t>(out);
  int vec = max_vec;
  while (vec > 1 && (inner % vec != 0 || addr_bits % (vec * sizeof(T)) != 0))
    vec /= 2;
  return vec;
}

// Widest vector the register kernel can use within its register budget.
template <typename T>
int strided_reg_vec(const void* in, const void* out, int axis_len,
                    int64_t inner) {
  int vec = static_cast<int>(16 / sizeof(T));
  while (vec * strided_reg_amax(axis_len) > kStridedRegValues)
    vec /= 2;
  return strided_vec<T>(in, out, inner, vec);
}

template <typename T>
int launch_strided_reg(hipStream_t stream, const void* in, void* out,
                       int64_t outer, int axis_len, int64_t inner, int vec,
                       bool stream_in) {
  switch (strided_reg_amax(axis_len)) {
  case 4:
    return launch_strided_reg_amax<T, 4>(stream, in, out, outer, axis_len,
                                         inner, vec, stream_in);
  case 8:
    return launch_strided_reg_amax<T, 8>(stream, in, out, outer, axis_len,
                                         inner, vec, stream_in);
  case 16:
    return launch_strided_reg_amax<T, 16>(stream, in, out, outer, axis_len,
                                          inner, vec, stream_in);
  case 32:
    return launch_strided_reg_amax<T, 32>(stream, in, out, outer, axis_len,
                                          inner, vec, stream_in);
  default:
    return launch_strided_reg_amax<T, kStridedRegMaxAxis>(
        stream, in, out, outer, axis_len, inner, vec, stream_in);
  }
}

// Online softmax update of a running (max, sum) with N values: one rescale
// for the batch, then one exp per value. A -inf value adds nothing, and is
// not run through the exp because (-inf) - (-inf) would turn the sum NaN
// while the max is still -inf. A NaN value must reach the sum so the whole
// group comes out NaN, as in the row kernels; fmaxf drops it from the max,
// so it is the sum that carries it.
template <int N>
__device__ inline void online_softmax_add(const float (&x)[N], float& m,
                                          float& s) {
  float bm = x[0];
#pragma unroll
  for (int k = 1; k < N; ++k)
    bm = fmaxf(bm, x[k]);
  if (bm > m) {
    s *= exp2f((m - bm) * LOG2E);
    m = bm;
  }
#pragma unroll
  for (int k = 0; k < N; ++k)
    s += x[k] == -INFINITY ? 0.0f : exp2f((x[k] - m) * LOG2E);
}

static constexpr int kSplitBatch = 4;

// Block of `tile` lanes along inner, each owning VEC adjacent groups, by
// blockDim.x / tile rows along the axis, a power of two. LDS holds one
// (max, sum) pair per group per thread: 2 * VEC * blockDim.x floats.
template <typename T, int VEC, bool STREAM>
__global__ void __launch_bounds__(kWideRowThreads)
    softmax_strided_split_kernel(const T* in, T* out, int64_t axis_len,
                                 int64_t inner_vecs, int64_t tiles, int tile) {
  using Raw = typename StreamVec<VEC * sizeof(T)>::type;
  extern __shared__ float smem[];
  float* part_m = smem;
  float* part_s = smem + VEC * blockDim.x;
  const int tid = threadIdx.x;
  const int tx = tid % tile;
  const int ty = tid / tile;
  const int rows = blockDim.x / tile;
  const int64_t o = blockIdx.x / tiles;
  const int64_t iv = (blockIdx.x - o * tiles) * tile + tx;
  const bool valid = iv < inner_vecs;
  const int64_t first = o * axis_len * inner_vecs + iv;
  const Raw* src = reinterpret_cast<const Raw*>(in) + first;
  Raw* dst = reinterpret_cast<Raw*>(out) + first;

  float m[VEC], s[VEC];
#pragma unroll
  for (int e = 0; e < VEC; ++e) {
    m[e] = -INFINITY;
    s[e] = 0.0f;
  }
  if (valid) {
    // Batches of kSplitBatch loads are issued together so a thread with a
    // long stretch of the axis keeps several in flight.
    // 64-bit: a + (kSplitBatch - 1) * rows and the tail step must not wrap
    // for an axis near INT_MAX.
    int64_t a = ty;
    for (; a + (kSplitBatch - 1) * rows < axis_len; a += kSplitBatch * rows) {
      Raw raw[kSplitBatch];
#pragma unroll
      for (int k = 0; k < kSplitBatch; ++k)
        raw[k] = src[(a + k * rows) * inner_vecs];
#pragma unroll
      for (int e = 0; e < VEC; ++e) {
        float x[kSplitBatch];
#pragma unroll
        for (int k = 0; k < kSplitBatch; ++k)
          x[k] = SoftmaxIO<T>::load(reinterpret_cast<const T *>(&raw[k])[e],
                                    SoftmaxIOParams<T>{});
        online_softmax_add(x, m[e], s[e]);
      }
    }
    for (; a < axis_len; a += rows) {
      const Raw raw = src[a * inner_vecs];
      const T* v = reinterpret_cast<const T*>(&raw);
#pragma unroll
      for (int e = 0; e < VEC; ++e) {
        const float x[1] = {SoftmaxIO<T>::load(v[e], SoftmaxIOParams<T>{})};
        online_softmax_add(x, m[e], s[e]);
      }
    }
  }
#pragma unroll
  for (int e = 0; e < VEC; ++e) {
    part_m[e * blockDim.x + tid] = m[e];
    part_s[e * blockDim.x + tid] = s[e];
  }
  __syncthreads();

  // Tree fold over the rows (a power of two), leaving row 0 with the result.
  for (int half = rows / 2; half > 0; half /= 2) {
    if (ty < half) {
#pragma unroll
      for (int e = 0; e < VEC; ++e) {
        const int k = e * blockDim.x + tid;
        const int j = k + half * tile;
        const float gm = fmaxf(part_m[k], part_m[j]);
        // An empty partial (sum 0, max -inf) is skipped because its rescale
        // would be (-inf) - (-inf); a NaN sum is kept so it reaches the group.
        float gs = 0.0f;
        if (part_s[k] != 0.0f)
          gs += part_s[k] * exp2f((part_m[k] - gm) * LOG2E);
        if (part_s[j] != 0.0f)
          gs += part_s[j] * exp2f((part_m[j] - gm) * LOG2E);
        part_m[k] = gm;
        part_s[k] = gs;
      }
    }
    __syncthreads();
  }

  if (valid) {
    float gm[VEC], inv[VEC];
#pragma unroll
    for (int e = 0; e < VEC; ++e) {
      gm[e] = part_m[e * blockDim.x + tx];
      inv[e] = 1.0f / part_s[e * blockDim.x + tx];
    }
    for (int64_t a = ty; a < axis_len; a += rows) {
      const Raw raw = load_vec<STREAM>(src + a * inner_vecs);
      const T* v = reinterpret_cast<const T*>(&raw);
      Raw r;
      T* w = reinterpret_cast<T*>(&r);
#pragma unroll
      for (int e = 0; e < VEC; ++e)
        w[e] = SoftmaxIO<T>::store(
            exp2f((SoftmaxIO<T>::load(v[e], SoftmaxIOParams<T>{}) - gm[e]) *
                  LOG2E) *
                inv[e],
            SoftmaxIOParams<T>{});
      dst[a * inner_vecs] = r;
    }
  }
}

template <typename T, int VEC>
int launch_strided_split_vec(hipStream_t stream, const void* in, void* out,
                             int64_t outer, int64_t axis_len, int64_t inner,
                             int tile, int threads, bool stream_in) {
  const int64_t inner_vecs = inner / VEC;
  const int64_t tiles = (inner_vecs + tile - 1) / tile;
  const int64_t blocks = outer * tiles;
  if (blocks > INT_MAX)
    return -1;
  (void)hipGetLastError();
  auto kernel = stream_in ? softmax_strided_split_kernel<T, VEC, true>
                          : softmax_strided_split_kernel<T, VEC, false>;
  kernel<<<static_cast<unsigned int>(blocks), threads,
           2 * VEC * threads * sizeof(float), stream>>>(
      static_cast<const T*>(in), static_cast<T*>(out), axis_len, inner_vecs,
      tiles, tile);
  return hipGetLastError();
}

// `tile` counts lanes, each covering `vec` groups; `vec` must divide `inner`
// and keep both buffers aligned. `threads / tile` must be a power of two.
template <typename T>
int launch_strided_split(hipStream_t stream, const void* in, void* out,
                         int64_t outer, int64_t axis_len, int64_t inner, int tile,
                         int threads, int vec, bool stream_in) {
  if constexpr (sizeof(T) <= 2)
    if (vec >= 8)
      return launch_strided_split_vec<T, 8>(stream, in, out, outer, axis_len,
                                            inner, tile, threads, stream_in);
  if (vec >= 4)
    return launch_strided_split_vec<T, 4>(stream, in, out, outer, axis_len,
                                          inner, tile, threads, stream_in);
  if (vec >= 2)
    return launch_strided_split_vec<T, 2>(stream, in, out, outer, axis_len,
                                          inner, tile, threads, stream_in);
  return launch_strided_split_vec<T, 1>(stream, in, out, outer, axis_len,
                                        inner, tile, threads, stream_in);
}

// Compute-unit count of the current device, cached per device ordinal. Sessions
// on different threads can reach their first strided softmax on one device
// together, so the cache is atomic. 0 means the probe failed.
int strided_device_cu_count() {
  constexpr int kMaxCachedDevices = 16;
  static std::atomic<int> cached[kMaxCachedDevices] = {};
  auto probe = [](int d) {
    int n = 0;
    return hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount,
                                 d) == hipSuccess
               ? n
               : 0;
  };
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0)
    return 0;
  if (dev >= kMaxCachedDevices)
    return probe(dev);
  int n = cached[dev].load(std::memory_order_relaxed);
  if (n == 0) {
    // A failed probe stores 0 and is retried; racing probes store one value.
    n = probe(dev);
    cached[dev].store(n, std::memory_order_relaxed);
  }
  return n;
}

// Threads in flight, per compute unit as counted by the device attribute,
// that cover memory latency. The register kernel needs this many to beat the
// split kernel, and the split kernel adds rows of threads along the axis
// until it reaches it.
static constexpr int kStridedThreadsPerCU = 1536;

// Last-level cache the split kernel's second pass relies on to reread its
// input (gfx1151: 32 MB).
static constexpr int64_t kStridedCacheBytes = 32ll << 20;

// Inner tile and block size of the split kernel, for `inner_vecs` lanes along
// inner of `lane_bytes` each. The tile is the smallest power of two covering
// them, at most 32 lanes. Rows of threads along the axis double, up to a
// 1024-thread block and no more rows than axis values, until
//  - the grid reaches the thread target. Small blocks are preferred: with the
//    same thread count, 64-thread blocks beat 256-thread ones because each
//    block's barrier and LDS combine is short.
//  - for an input larger than the cache, the columns resident at once fit in
//    half of it. Each column's axis is read by the first pass and reread by
//    the second; with fewer rows the second pass misses and rereads DRAM
//    (1x100x512x512 fp32: 4 rows 15% faster than 1).
void pick_strided_split_shape(int64_t outer, int64_t axis_len, int64_t inner_vecs,
                              int lane_bytes, int cus, int wave, int* tile,
                              int* threads) {
  int t = 32;
  while (t > 1 && t / 2 >= inner_vecs)
    t /= 2;
  const int64_t blocks = outer * ((inner_vecs + t - 1) / t);
  const int64_t target = static_cast<int64_t>(kStridedThreadsPerCU) * cus;
  const int64_t cols = blocks * t;
  const int64_t col_bytes = static_cast<int64_t>(lane_bytes) * axis_len;
  const bool over_cache = cols * col_bytes > kStridedCacheBytes;
  auto resident_bytes = [&](int rows) {
    const int64_t resident = target / rows < cols ? target / rows : cols;
    return resident * col_bytes;
  };
  int rows = 1;
  while (t * rows * 2 <= kWideRowThreads && rows * 2 <= axis_len &&
         (t * rows < wave || blocks * t * rows < target ||
          (over_cache && resident_bytes(rows) > kStridedCacheBytes / 2)))
    rows *= 2;
  *tile = t;
  *threads = t * rows;
}

template <typename T>
int launch_softmax_strided(void* stream_ptr, const void* input, void* output,
                           int64_t outer, int64_t axis_len, int64_t inner) {
  if (outer == 0 || axis_len == 0 || inner == 0)
    return 0;
  if (!input || !output || outer < 0 || axis_len < 0 || inner < 0)
    return -1;
  // The contiguous case is the row kernel over outer rows of axis_len.
  if (inner == 1) {
    if (outer > INT_MAX || axis_len > INT_MAX)
      return -1;
    return launch_softmax<T, false>(stream_ptr, input, output,
                                    static_cast<int>(outer),
                                    static_cast<int>(axis_len));
  }
  if (axis_len > INT_MAX)
    return -1;
  hipStream_t stream = static_cast<hipStream_t>(stream_ptr);
  const int len = static_cast<int>(axis_len);
  const int probed_cus = strided_device_cu_count();
  const int cus = probed_cus > 0 ? probed_cus : 1;
  const bool stream_in =
      outer * axis_len * inner * static_cast<int64_t>(sizeof(T)) >=
      kStridedStreamBytes;

  if (len <= kStridedRegMaxAxis) {
    const int vec = strided_reg_vec<T>(input, output, len, inner);
    if (outer * (inner / vec) >=
        static_cast<int64_t>(kStridedThreadsPerCU) * cus)
      return launch_strided_reg<T>(stream, input, output, outer, len, inner,
                                   vec, stream_in);
  }
  const int vec =
      strided_vec<T>(input, output, inner, static_cast<int>(16 / sizeof(T)));
  int tile, threads;
  pick_strided_split_shape(outer, axis_len, inner / vec,
                           vec * static_cast<int>(sizeof(T)), cus,
                           hipdnn_device_wave_size(), &tile, &threads);
  return launch_strided_split<T>(stream, input, output, outer, axis_len, inner,
                                 tile, threads, vec, stream_in);
}

} // namespace

extern "C" int hip_softmax_strided_fp16(void* stream_ptr, const void* input,
                                        void* output, int64_t outer,
                                        int64_t axis_len, int64_t inner) {
  return launch_softmax_strided<__half>(stream_ptr, input, output, outer,
                                        axis_len, inner);
}

extern "C" int hip_softmax_strided_bf16(void* stream_ptr, const void* input,
                                        void* output, int64_t outer,
                                        int64_t axis_len, int64_t inner) {
  return launch_softmax_strided<__hip_bfloat16>(stream_ptr, input, output,
                                                outer, axis_len, inner);
}

extern "C" int hip_softmax_strided_fp32(void* stream_ptr, const void* input,
                                        void* output, int64_t outer,
                                        int64_t axis_len, int64_t inner) {
  return launch_softmax_strided<float>(stream_ptr, input, output, outer,
                                       axis_len, inner);
}

extern "C" int hip_softmax_row_2d(void* stream_ptr, const void* input,
                                    void* output, int rows, int cols) {
  return launch_softmax<__half, false>(stream_ptr, input, output, rows, cols);
}

extern "C" int hip_softmax_row_2d_bf16(void* stream_ptr, const void* input,
                                         void* output, int rows, int cols) {
  return launch_softmax<__hip_bfloat16, false>(stream_ptr, input, output, rows,
                                               cols);
}

extern "C" int hip_softmax_row_2d_fp32(void* stream_ptr, const void* input,
                                         void* output, int rows, int cols) {
  return launch_softmax<float, false>(stream_ptr, input, output, rows, cols);
}

// The softmax with quantized I/O. There is no quantized log softmax.
extern "C" int hip_softmax_row_2d_qdq(void* stream_ptr, const void* input,
                                      void* output, int rows, int cols,
                                      int hip_dtype, const hip_qdq_io_t* io) {
  if (!io || !(io->in_scale > 0.0f) || !(io->out_scale > 0.0f))
    return -1;
  return hip_qdq_dispatch(hip_dtype, [&](auto tag) {
    using T = typename decltype(tag)::type;
    return launch_softmax<T, false>(stream_ptr, input, output, rows, cols, *io);
  });
}

// Log softmax, `x - max - log(sum(exp(x - max)))` per row, from the same
// kernels with the exponent kept out of the output.
extern "C" int hip_log_softmax_row_2d(void* stream_ptr, const void* input,
                                        void* output, int rows, int cols) {
  return launch_softmax<__half, true>(stream_ptr, input, output, rows, cols);
}

extern "C" int hip_log_softmax_row_2d_bf16(void* stream_ptr,
                                             const void* input, void* output,
                                             int rows, int cols) {
  return launch_softmax<__hip_bfloat16, true>(stream_ptr, input, output, rows,
                                              cols);
}

extern "C" int hip_log_softmax_row_2d_fp32(void* stream_ptr,
                                             const void* input, void* output,
                                             int rows, int cols) {
  return launch_softmax<float, true>(stream_ptr, input, output, rows, cols);
}

// Kept for callers that hold a single buffer. Every kernel above tolerates
// its source and destination being the same pointer.
extern "C" int hip_softmax_row_2d_inplace(void* stream_ptr, void* data,
                                            int rows, int cols) {
  return hip_softmax_row_2d(stream_ptr, data, data, rows, cols);
}

extern "C" int hip_softmax_row_2d_inplace_fp32(void* stream_ptr, void* data,
                                                 int rows, int cols) {
  return hip_softmax_row_2d_fp32(stream_ptr, data, data, rows, cols);
}
