/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip_custom_kernels.h"
#include "debug_log.h"
#include "hip_qdq_io.h"

#include <type_traits>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <cstdio>
#include <cfloat>
#include <cmath>
#include <initializer_list>

// =============================================================================
// Pool — MaxPool / AveragePool / LpPool (1D / 2D / 3D)
// =============================================================================
//
// One thread per output element (windows of kWideMinWindow+ elements without
// argmax indices and with 32-bit extents use pool_wide_kernel instead).
// Output is laid out row-major over
// (N, C, O_1, O_2, O_3) where unused trailing axes are size 1.  For each
// thread we walk its `kernel_shape` window (with stride / pad / dilation)
// over the input plane(s).  Positions that fall in the pad region (outside
// the input bounds) are skipped — they contribute neither to value nor to
// indices, matching ONNX semantics.  `mode` selects the reduction:
//   MAX     : pick the max value; when `indices` is non-null also write the
//             row-major flat index in the unpadded input.
//   AVERAGE : sum the window, divide by the divisor (count_include_pad picks
//             the in-bounds element count vs the full kernel volume).
//   LP      : sum |v|^p over the window, then take the p-th root.
// Accumulation is in float regardless of dtype to keep precision on fp16 /
// bf16 inputs.

namespace {

// Reduction modes (mirror HIPDNN_EP_POOL_* in hipdnn_ep_runtime.h).
constexpr int kPoolAverage = 0;
constexpr int kPoolMax = 1;
constexpr int kPoolLp = 2;

// Element I/O: fp32 conversion for the float types, dequantize / quantize for
// the integer types of a pool with quantized I/O (hip_qdq_io.h). A max pool of
// 8-bit codes takes the small-window kernels with PoolCodeIo instead.
} // namespace

// This file's bf16 type (hip_bfloat16.h) is not the one of hip_bf16.h.
template <> struct HipKernelIo<hip_bfloat16> {
  using Params = HipNoQdqIo;
  __device__ static inline float load(hip_bfloat16 v, const Params&) {
    return static_cast<float>(v);
  }
  __device__ static inline hip_bfloat16 store(float v, const Params&) {
    return hip_bfloat16(v);
  }
};

namespace {

template <typename T> using PoolIo = HipKernelIo<T>;
template <typename T> using PoolIoParams = typename HipKernelIo<T>::Params;

// 8- and 16-bit codes, for a max pool only: a float holds every code exactly and the
// maximum of the floats is the float of the largest code. -FLT_MAX is the
// maximum of a window that holds pad cells only; such a window gives 0, as in
// pool_max_int_kernel.
template <typename T> struct PoolCodeIo {
  using Params = HipNoQdqIo;
  __device__ static inline float load(T v, const Params&) {
    return static_cast<float>(v);
  }
  __device__ static inline T store(float v, const Params&) {
    return v == -FLT_MAX ? T(0) : static_cast<T>(v);
  }
};

template <typename T>
__global__ void pool_kernel(const T* __restrict__ input,
                            T* __restrict__ output,
                            int64_t* __restrict__ indices,
                            int mode,
                            int count_include_pad,
                            int p,
                            int spatial_rank,
                            int64_t N, int64_t C,
                            int64_t in0, int64_t in1, int64_t in2,
                            int64_t out0, int64_t out1, int64_t out2,
                            int64_t k0, int64_t k1, int64_t k2,
                            int64_t s0, int64_t s1, int64_t s2,
                            int64_t p0, int64_t p1, int64_t p2,
                            int64_t d0, int64_t d1, int64_t d2,
                            int64_t total_outputs, PoolIoParams<T> io) {
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total_outputs) return;

  // Decode (n, c, o0, o1, o2) from tid using the row-major output layout.
  int64_t plane = out0 * out1 * out2;
  int64_t channel_stride = plane;          // per (n, c)
  int64_t batch_stride = C * channel_stride;

  int64_t n = tid / batch_stride;
  int64_t rem = tid - n * batch_stride;
  int64_t c = rem / channel_stride;
  rem -= c * channel_stride;
  int64_t o0 = rem / (out1 * out2);
  int64_t r1 = rem - o0 * (out1 * out2);
  int64_t o1 = r1 / out2;
  int64_t o2 = r1 - o1 * out2;

  int64_t base_in = (n * C + c) * (in0 * in1 * in2);
  int64_t in_stride0 = in1 * in2;
  int64_t in_stride1 = in2;

  // Window start (in input coords, may be negative when pad_begin > 0).
  int64_t start0 = o0 * s0 - p0;
  int64_t start1 = o1 * s1 - p1;
  int64_t start2 = o2 * s2 - p2;

  // Accumulators shared by the three modes (only the relevant one is used).
  float best = -FLT_MAX;     // MAX
  int64_t best_idx = -1;     // MAX
  float sum = 0.0f;          // AVERAGE / LP
  int64_t valid_count = 0;   // AVERAGE (count_include_pad == 0)
  float pf = static_cast<float>(p);

  // Loop bounds collapse to single iteration when spatial_rank < 3 because
  // the unused-axis kernel size is 1, stride 1, dilation 1, pad 0 — leaving
  // exactly index 0.
  for (int64_t i0 = 0; i0 < k0; ++i0) {
    int64_t x0 = start0 + i0 * d0;
    if (x0 < 0 || x0 >= in0) continue;
    for (int64_t i1 = 0; i1 < k1; ++i1) {
      int64_t x1 = start1 + i1 * d1;
      if (x1 < 0 || x1 >= in1) continue;
      for (int64_t i2 = 0; i2 < k2; ++i2) {
        int64_t x2 = start2 + i2 * d2;
        if (x2 < 0 || x2 >= in2) continue;

        int64_t in_off = x0 * in_stride0 + x1 * in_stride1 + x2;
        int64_t flat = base_in + in_off;
        float v = PoolIo<T>::load(input[flat], io);

        if (mode == kPoolMax) {
          if (v > best) {
            best = v;
            best_idx = flat;
          }
        } else if (mode == kPoolLp) {
          sum += powf(fabsf(v), pf);
        } else { // AVERAGE
          sum += v;
          ++valid_count;
        }
      }
    }
  }

  float result;
  if (mode == kPoolMax) {
    result = best;
  } else if (mode == kPoolLp) {
    result = powf(sum, 1.0f / pf);
  } else { // AVERAGE
    // count_include_pad == 1 divides by the full kernel volume (pad cells
    // contributed 0 to the sum); otherwise divide by the in-bounds count.
    int64_t divisor = count_include_pad ? (k0 * k1 * k2) : valid_count;
    result = (divisor > 0) ? (sum / static_cast<float>(divisor)) : 0.0f;
  }

  output[tid] = PoolIo<T>::store(result, io);
  if (mode == kPoolMax && indices) indices[tid] = best_idx;
}

// Large windows: one output per one-thread-per-output pass leaves few threads,
// each walking the whole window serially. Here a group of kWideGroup lanes
// shares one output, strides the flattened window (consecutive lanes read
// consecutive innermost elements), and combines partials with shuffles.
// Same semantics as pool_kernel; argmax indices are not produced.
//
// All index math is 32-bit (the host checks the extents fit). A lane advances
// its flattened window position by kWideGroup with a carry decode, so the
// loop has no divisions, and out-of-bounds taps are masked rather than
// branched around so the unrolled loop keeps several loads in flight.
constexpr int kWideGroup = 32;
constexpr int64_t kWideMinWindow = 64;

struct WideShape {
  int in0, in1, in2;
  int out0, out1, out2;
  int k0, k1, k2;
  int s0, s1, s2;
  int p0, p1, p2;
  int d0, d1, d2;
  int total;
  // kWideGroup == step0 * k1 * k2 + step1 * k2 + step2 with step1 < k1 and
  // step2 < k2.
  int step0, step1, step2;
};

template <typename T>
__global__ void pool_wide_kernel(const T* __restrict__ input,
                                 T* __restrict__ output, int mode,
                                 int count_include_pad, int p, WideShape s,
                                 PoolIoParams<T> io) {
  int gid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  int tid = gid / kWideGroup;
  int lane = static_cast<int>(threadIdx.x % kWideGroup);
  // Every lane stays to the end because the shuffles need the whole group.
  bool active = tid < s.total;
  if (!active) tid = 0;

  int o2 = tid % s.out2;
  int t = tid / s.out2;
  int o1 = t % s.out1;
  t /= s.out1;
  int o0 = t % s.out0;
  int nc = t / s.out0;
  int k12 = s.k1 * s.k2;
  int kvol = s.k0 * k12;

  const T* base = input + static_cast<int64_t>(nc) * s.in0 * s.in1 * s.in2;
  int start0 = o0 * s.s0 - s.p0;
  int start1 = o1 * s.s1 - s.p1;
  int start2 = o2 * s.s2 - s.p2;

  float best = -FLT_MAX;
  float sum = 0.0f;
  int valid_count = 0;
  float pf = static_cast<float>(p);

  int i0 = lane / k12;
  int i1 = (lane - i0 * k12) / s.k2;
  int i2 = lane - i0 * k12 - i1 * s.k2;
#pragma unroll 4
  for (int w = lane; w < kvol; w += kWideGroup) {
    int x0 = start0 + i0 * s.d0;
    int x1 = start1 + i1 * s.d1;
    int x2 = start2 + i2 * s.d2;
    bool in_bounds = static_cast<unsigned>(x0) < static_cast<unsigned>(s.in0) &&
                     static_cast<unsigned>(x1) < static_cast<unsigned>(s.in1) &&
                     static_cast<unsigned>(x2) < static_cast<unsigned>(s.in2);
    int off = in_bounds ? (x0 * s.in1 + x1) * s.in2 + x2 : 0;
    float v = PoolIo<T>::load(base[off], io);
    if (mode == kPoolMax) {
      best = in_bounds ? fmaxf(best, v) : best;
    } else if (mode == kPoolLp) {
      sum += in_bounds ? powf(fabsf(v), pf) : 0.0f;
    } else {
      sum += in_bounds ? v : 0.0f;
      valid_count += in_bounds ? 1 : 0;
    }
    i2 += s.step2;
    if (i2 >= s.k2) {
      i2 -= s.k2;
      ++i1;
    }
    i1 += s.step1;
    if (i1 >= s.k1) {
      i1 -= s.k1;
      ++i0;
    }
    i0 += s.step0;
  }

  for (int off = kWideGroup / 2; off > 0; off /= 2) {
    best = fmaxf(best, __shfl_xor(best, off, kWideGroup));
    sum += __shfl_xor(sum, off, kWideGroup);
    valid_count += __shfl_xor(valid_count, off, kWideGroup);
  }
  if (!active || lane != 0) return;

  float result;
  if (mode == kPoolMax) {
    result = best;
  } else if (mode == kPoolLp) {
    result = powf(sum, 1.0f / pf);
  } else {
    int64_t divisor = count_include_pad ? kvol : valid_count;
    result = (divisor > 0) ? (sum / static_cast<float>(divisor)) : 0.0f;
  }
  output[tid] = PoolIo<T>::store(result, io);
}

// Small square 2-D windows (2x2 to 7x7, below the wide kernel's
// kWideMinWindow taps): with a handful of taps per output, pool_kernel is bound
// by its per-output index decode and window-loop overhead rather than by
// memory. A thread here produces V adjacent outputs of one row with the
// window size fixed at compile time and 32-bit index math. Average and Max
// only, no argmax indices; same semantics as pool_kernel.
constexpr int kSmallBlock = 256;

struct SmallShape {
  int H, W, OH, OW;
  int s, p0, p1;
  int groups;  // N * C * OH * ceil(OW / V)
  int owg;     // ceil(OW / V)
};

template <typename T, int K, int V, typename IO>
__global__ void __launch_bounds__(kSmallBlock)
pool_small_kernel(const T* __restrict__ input, T* __restrict__ output, int mode,
                  int count_include_pad, SmallShape s,
                  typename IO::Params io) {
  const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (g >= s.groups) return;
  const int og = g % s.owg;
  const int t = g / s.owg;
  const int oh = t % s.OH;
  const int nc = t / s.OH;
  const int ow0 = og * V;
  const T* base = input + static_cast<size_t>(nc) * s.H * s.W;
  const int ih0 = oh * s.s - s.p0;
  const int iw0 = ow0 * s.s - s.p1;

  float best[V], sum[V];
  int count[V];
#pragma unroll
  for (int v = 0; v < V; ++v) {
    best[v] = -FLT_MAX;
    sum[v] = 0.0f;
    count[v] = 0;
  }
#pragma unroll
  for (int r = 0; r < K; ++r) {
    const int ih = ih0 + r;
    if (static_cast<unsigned>(ih) >= static_cast<unsigned>(s.H)) continue;
    const T* row = base + ih * s.W;
#pragma unroll
    for (int v = 0; v < V; ++v) {
#pragma unroll
      for (int c = 0; c < K; ++c) {
        const int iw = iw0 + v * s.s + c;
        const bool ok = static_cast<unsigned>(iw) < static_cast<unsigned>(s.W);
        const float x = IO::load(row[ok ? iw : 0], io);
        best[v] = ok ? fmaxf(best[v], x) : best[v];
        sum[v] += ok ? x : 0.0f;
        count[v] += ok ? 1 : 0;
      }
    }
  }
  T* o = output + (static_cast<size_t>(nc) * s.OH + oh) * s.OW + ow0;
#pragma unroll
  for (int v = 0; v < V; ++v) {
    float result;
    if (mode == kPoolMax) {
      result = best[v];
    } else {
      const int divisor = count_include_pad ? K * K : count[v];
      result = divisor > 0 ? sum[v] / static_cast<float>(divisor) : 0.0f;
    }
    if (ow0 + v < s.OW) o[v] = IO::store(result, io);
  }
}

// KxK stride-K windows (K even) that tile the input exactly (no padding,
// OW == W / K, OH <= H / K): each input row segment of a thread's outputs is
// K / 2 aligned 16-byte loads and its V = 8 / sizeof(T) outputs one 8-byte
// store. The host checks the row pitches keep every access aligned.
template <typename T, int K, typename IO>
__global__ void __launch_bounds__(kSmallBlock)
pool_tile_vec_kernel(const T* __restrict__ input, T* __restrict__ output,
                     int mode, SmallShape s, typename IO::Params io) {
  static_assert(K % 2 == 0, "a row segment is whole 16-byte loads");
  constexpr int V = 8 / sizeof(T);
  const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (g >= s.groups) return;
  const int og = g % s.owg;
  const int t = g / s.owg;
  const int oh = t % s.OH;
  const int nc = t / s.OH;
  const int ow0 = og * V;
  const T* r0 = input + (static_cast<size_t>(nc) * s.H + K * oh) * s.W + K * ow0;
  alignas(16) T a[K][K * V];
#pragma unroll
  for (int r = 0; r < K; ++r)
#pragma unroll
    for (int l = 0; l < K / 2; ++l)
      reinterpret_cast<uint4*>(a[r])[l] =
          reinterpret_cast<const uint4*>(r0 + r * s.W)[l];
  alignas(8) T res[V];
#pragma unroll
  for (int v = 0; v < V; ++v) {
    // Max starts from -FLT_MAX like the other pool kernels, so an all-NaN or
    // all -inf window gives the same value on every path.
    float best = -FLT_MAX, sum = 0.0f;
#pragma unroll
    for (int r = 0; r < K; ++r)
#pragma unroll
      for (int c = 0; c < K; ++c) {
        const float x = IO::load(a[r][K * v + c], io);
        best = fmaxf(best, x);
        sum += x;
      }
    res[v] = IO::store(mode == kPoolMax ? best : sum * (1.0f / (K * K)), io);
  }
  *reinterpret_cast<uint2*>(output + (static_cast<size_t>(nc) * s.OH + oh) * s.OW +
                            ow0) = *reinterpret_cast<const uint2*>(res);
}

template <typename T, typename IO, int K, int V, bool Vec = false>
static hipError_t launchSmall(hipStream_t stream, const void* input,
                              void* output, int mode, int count_include_pad,
                              SmallShape s, typename IO::Params io) {
  s.owg = (s.OW + V - 1) / V;
  const int64_t groups = static_cast<int64_t>(s.groups) * s.owg;
  s.groups = static_cast<int>(groups);
  const dim3 grid(static_cast<unsigned>((groups + kSmallBlock - 1) / kSmallBlock));
  (void)hipGetLastError();
  if constexpr (Vec)
    hipLaunchKernelGGL((pool_tile_vec_kernel<T, K, IO>), grid,
                       dim3(kSmallBlock), 0, stream,
                       static_cast<const T*>(input), static_cast<T*>(output),
                       mode, s, io);
  else
    hipLaunchKernelGGL((pool_small_kernel<T, K, V, IO>), grid,
                       dim3(kSmallBlock), 0, stream,
                       static_cast<const T*>(input), static_cast<T*>(output),
                       mode, count_include_pad, s, io);
  return hipGetLastError();
}

// Returns true and sets *err when a small-window kernel handled the pool. IO
// is the element I/O of the kernel: PoolIo<T>, or PoolCodeIo<T> for a max pool
// of codes.
template <typename T, typename IO = PoolIo<T>>
static bool trySmallPool(hipStream_t stream, const void* input, void* output,
                         void* indices, int mode, int count_include_pad,
                         int64_t N, int64_t C, int64_t in0, int64_t in1,
                         int64_t in2, int64_t out0, int64_t out1, int64_t out2,
                         int64_t k0, int64_t k1, int64_t k2, int64_t s0,
                         int64_t s1, int64_t p0, int64_t p1, int64_t p2,
                         int64_t d0, int64_t d1, hipError_t* err,
                         typename IO::Params io = {}) {
  if constexpr (sizeof(T) > 4) {
    return false;
  } else {
    if (indices || (mode != kPoolAverage && mode != kPoolMax)) return false;
    if (in2 != 1 || out2 != 1 || k2 != 1 || p2 != 0 || d0 != 1 || d1 != 1)
      return false;
    if (k0 != k1 || k0 < 2 || k0 * k0 >= kWideMinWindow || s0 != s1 || s0 < 1)
      return false;
    if (p0 < 0 || p1 < 0 || p0 >= k0 || p1 >= k1) return false;
    // A zero extent has no element 0 for the masked load below. pool_kernel
    // skips those taps before loading.
    if (in0 <= 0 || in1 <= 0) return false;
    const int64_t planes = N * C;
    if (planes * in0 * in1 > INT32_MAX || planes * out0 * out1 > INT32_MAX ||
        out0 * s0 + k0 > INT32_MAX || out1 * s1 + k1 > INT32_MAX)
      return false;
    SmallShape s{};
    s.H = static_cast<int>(in0);
    s.W = static_cast<int>(in1);
    s.OH = static_cast<int>(out0);
    s.OW = static_cast<int>(out1);
    s.s = static_cast<int>(s0);
    s.p0 = static_cast<int>(p0);
    s.p1 = static_cast<int>(p1);
    s.groups = static_cast<int>(planes * out0);
    constexpr int kVecOut = 8 / sizeof(T);
    const bool vec = (k0 == 2 || k0 == 4) && s0 == k0 && p0 == 0 && p1 == 0 &&
                     k0 * out1 == in1 && k0 * out0 <= in0 &&
                     out1 % kVecOut == 0 &&
                     (in1 * sizeof(T)) % 16 == 0 &&
                     (out1 * sizeof(T)) % 8 == 0 &&
                     reinterpret_cast<uintptr_t>(input) % 16 == 0 &&
                     reinterpret_cast<uintptr_t>(output) % 8 == 0;
    const int cip = count_include_pad;
    if (vec && k0 == 2)
      *err = launchSmall<T, IO, 2, kVecOut, true>(stream, input, output, mode, cip, s, io);
    else if (vec)
      *err = launchSmall<T, IO, 4, kVecOut, true>(stream, input, output, mode, cip, s, io);
    else if (k0 == 2)
      *err = launchSmall<T, IO, 2, 2>(stream, input, output, mode, cip, s, io);
    else if (k0 == 3 && s0 == 1)
      *err = launchSmall<T, IO, 3, 4>(stream, input, output, mode, cip, s, io);
    else if (k0 == 3)
      *err = launchSmall<T, IO, 3, 2>(stream, input, output, mode, cip, s, io);
    else if (k0 == 4)
      *err = launchSmall<T, IO, 4, 2>(stream, input, output, mode, cip, s, io);
    else if (k0 == 5)
      *err = launchSmall<T, IO, 5, 2>(stream, input, output, mode, cip, s, io);
    else if (k0 == 6)
      *err = launchSmall<T, IO, 6, 2>(stream, input, output, mode, cip, s, io);
    else
      *err = launchSmall<T, IO, 7, 2>(stream, input, output, mode, cip, s, io);
    return true;
  }
}

// Stride-1 2-D max pool with a window of kSeparableMinWindow+ taps, as a row
// max then a column max: k0 + k1 compares per output instead of k0 * k1. The
// YOLO SPP block pools one plane with 5x5, 9x9 and 13x13 windows (stride 1,
// pad k / 2), where the direct kernels took 0.2-0.5 ms per pool on gfx1151
// against ~10 us this way. One block owns one (n, c) plane and keeps it and
// its row maxima in LDS, so the plane must fit kSeparableMaxLds. Same
// semantics as pool_kernel's max: pad taps are skipped, the max starts at
// -FLT_MAX and takes `v > best`, so NaN never wins; integer codes compare
// exactly in float. IO is the element I/O of the other kernels: PoolIo<T> for
// the float types, PoolCodeIo<T> for the codes of an integer max pool.
constexpr int64_t kSeparableMinWindow = 25;
constexpr int64_t kSeparableMaxLds = 48 * 1024;
constexpr int kSeparableBlock = 256;

template <typename T, typename IO>
__global__ void __launch_bounds__(kSeparableBlock)
pool_max_separable_kernel(const T* __restrict__ input, T* __restrict__ output,
                          int in0, int in1, int out0, int out1, int k0, int k1,
                          int p0, int p1, typename IO::Params io) {
  extern __shared__ float sep_lds[];
  float* plane = sep_lds;              // [in0, in1]
  float* rows = sep_lds + in0 * in1;   // [in0, out1]: max along axis 1
  const T* src = input + static_cast<int64_t>(blockIdx.x) * in0 * in1;
  T* dst = output + static_cast<int64_t>(blockIdx.x) * out0 * out1;

  for (int i = threadIdx.x; i < in0 * in1; i += blockDim.x)
    plane[i] = IO::load(src[i], io);
  __syncthreads();
  for (int i = threadIdx.x; i < in0 * out1; i += blockDim.x) {
    int y = i / out1;
    int x = i - y * out1;
    float best = -FLT_MAX;
    for (int t = 0; t < k1; ++t) {
      int ix = x - p1 + t;
      if (ix >= 0 && ix < in1) {
        float v = plane[y * in1 + ix];
        if (v > best) best = v;
      }
    }
    rows[i] = best;
  }
  __syncthreads();
  for (int i = threadIdx.x; i < out0 * out1; i += blockDim.x) {
    int y = i / out1;
    int x = i - y * out1;
    float best = -FLT_MAX;
    for (int t = 0; t < k0; ++t) {
      int iy = y - p0 + t;
      if (iy >= 0 && iy < in0) {
        float v = rows[iy * out1 + x];
        if (v > best) best = v;
      }
    }
    dst[i] = IO::store(best, io);
  }
}

template <typename T, typename IO = PoolIo<T>>
static bool trySeparableMaxPool(hipStream_t stream, const void* input,
                                void* output, void* indices, int mode,
                                int64_t N, int64_t C, int64_t in0, int64_t in1,
                                int64_t in2, int64_t out0, int64_t out1,
                                int64_t out2, int64_t k0, int64_t k1,
                                int64_t k2, int64_t s0, int64_t s1, int64_t p0,
                                int64_t p1, int64_t p2, int64_t d0, int64_t d1,
                                hipError_t* err) {
  if (indices || mode != kPoolMax) return false;
  if (in2 != 1 || out2 != 1 || k2 != 1 || p2 != 0) return false;
  if (s0 != 1 || s1 != 1 || d0 != 1 || d1 != 1) return false;
  if (k0 * k1 < kSeparableMinWindow || k0 < 1 || k1 < 1) return false;
  if (p0 < 0 || p1 < 0 || in0 <= 0 || in1 <= 0 || out0 <= 0 || out1 <= 0)
    return false;
  int64_t lds = (in0 * in1 + in0 * out1) * static_cast<int64_t>(sizeof(float));
  int64_t planes = N * C;
  if (lds > kSeparableMaxLds || planes <= 0 || planes > INT32_MAX ||
      out0 * out1 > INT32_MAX)
    return false;
  (void)hipGetLastError();
  hipLaunchKernelGGL((pool_max_separable_kernel<T, IO>),
                     dim3(static_cast<unsigned>(planes)), dim3(kSeparableBlock),
                     static_cast<size_t>(lds), stream,
                     static_cast<const T*>(input), static_cast<T*>(output),
                     static_cast<int>(in0), static_cast<int>(in1),
                     static_cast<int>(out0), static_cast<int>(out1),
                     static_cast<int>(k0), static_cast<int>(k1),
                     static_cast<int>(p0), static_cast<int>(p1),
                     typename IO::Params{});
  *err = hipGetLastError();
  return true;
}

template <typename T>
static int launch(hipStream_t stream, const void* input, void* output,
                  void* indices, int mode, int count_include_pad, int p,
                  int spatial_rank,
                  int64_t N, int64_t C,
                  int64_t in0, int64_t in1, int64_t in2,
                  int64_t out0, int64_t out1, int64_t out2,
                  int64_t k0, int64_t k1, int64_t k2,
                  int64_t s0, int64_t s1, int64_t s2,
                  int64_t p0, int64_t p1, int64_t p2,
                  int64_t d0, int64_t d1, int64_t d2,
                  PoolIoParams<T> io = {}) {
  int64_t total = N * C * out0 * out1 * out2;
  if (total <= 0) return 0;
  int block = 256;

  // The small-window kernels exist once per element type; 16-bit codes with
  // quantized I/O take the general kernels below instead of a set of their
  // own.
  constexpr bool kSmallWindows = !std::is_integral_v<T> || sizeof(T) == 1;
  hipError_t small_err = hipSuccess;
  bool small = false;
  // A stride-1 max pool of 25 or more taps on the float types, which carry no
  // quantized I/O: the separable kernel. Codes and quantized I/O keep the
  // kernels below.
  if constexpr (!std::is_integral_v<T> && sizeof(T) <= 4) {
    if (trySeparableMaxPool<T>(stream, input, output, indices, mode, N, C, in0,
                               in1, in2, out0, out1, out2, k0, k1, k2, s0, s1,
                               p0, p1, p2, d0, d1, &small_err)) {
      if (small_err != hipSuccess)
        fprintf(stderr,
                "[custom_kernels] hip_pool separable launch failed: %s\n",
                hipGetErrorString(small_err));
      return static_cast<int>(small_err);
    }
  }
  if constexpr (kSmallWindows)
    small = trySmallPool<T>(stream, input, output, indices, mode,
                            count_include_pad, N, C, in0, in1, in2, out0, out1,
                            out2, k0, k1, k2, s0, s1, p0, p1, p2, d0, d1,
                            &small_err, io);
  if (small) {
    if (small_err != hipSuccess)
      fprintf(stderr, "[custom_kernels] hip_pool small launch failed: %s\n",
              hipGetErrorString(small_err));
    return static_cast<int>(small_err);
  }

  auto fits = [](std::initializer_list<int64_t> vals) {
    for (int64_t v : vals)
      if (v < INT32_MIN || v > INT32_MAX)
        return false;
    return true;
  };
  // A zero extent has no element 0 for the wide kernel's masked load.
  // pool_kernel skips those taps before loading.
  if (!indices && k0 * k1 * k2 >= kWideMinWindow &&
      in0 > 0 && in1 > 0 && in2 > 0 &&
      fits({total * kWideGroup + block, in0 * in1 * in2, N * C * in0 * in1 * in2,
            k0 * k1 * k2 + kWideGroup, out0 * s0 + k0 * d0, out1 * s1 + k1 * d1,
            out2 * s2 + k2 * d2, p0, p1, p2})) {
    WideShape ws;
    ws.in0 = static_cast<int>(in0);
    ws.in1 = static_cast<int>(in1);
    ws.in2 = static_cast<int>(in2);
    ws.out0 = static_cast<int>(out0);
    ws.out1 = static_cast<int>(out1);
    ws.out2 = static_cast<int>(out2);
    ws.k0 = static_cast<int>(k0);
    ws.k1 = static_cast<int>(k1);
    ws.k2 = static_cast<int>(k2);
    ws.s0 = static_cast<int>(s0);
    ws.s1 = static_cast<int>(s1);
    ws.s2 = static_cast<int>(s2);
    ws.p0 = static_cast<int>(p0);
    ws.p1 = static_cast<int>(p1);
    ws.p2 = static_cast<int>(p2);
    ws.d0 = static_cast<int>(d0);
    ws.d1 = static_cast<int>(d1);
    ws.d2 = static_cast<int>(d2);
    ws.total = static_cast<int>(total);
    int k12 = ws.k1 * ws.k2;
    ws.step0 = kWideGroup / k12;
    ws.step1 = (kWideGroup % k12) / ws.k2;
    ws.step2 = kWideGroup % ws.k2;
    int64_t wide_grid = (total * kWideGroup + block - 1) / block;
    (void)hipGetLastError();
    hipLaunchKernelGGL(pool_wide_kernel<T>,
                       dim3(static_cast<unsigned>(wide_grid)), dim3(block),
                       0, stream,
                       static_cast<const T*>(input), static_cast<T*>(output),
                       mode, count_include_pad, p, ws, io);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess)
      fprintf(stderr, "[custom_kernels] hip_pool wide launch failed: %s\n",
              hipGetErrorString(err));
    return static_cast<int>(err);
  }

  int64_t grid = (total + block - 1) / block;

  (void)hipGetLastError();
  hipLaunchKernelGGL(pool_kernel<T>,
                     dim3(static_cast<unsigned>(grid)), dim3(block),
                     0, stream,
                     static_cast<const T*>(input), static_cast<T*>(output),
                     static_cast<int64_t*>(indices),
                     mode, count_include_pad, p,
                     spatial_rank, N, C,
                     in0, in1, in2,
                     out0, out1, out2,
                     k0, k1, k2,
                     s0, s1, s2,
                     p0, p1, p2,
                     d0, d1, d2,
                     total, io);

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_pool launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

// Integer MaxPool. Compare in the storage type so ui8 200 > 100 stays
// unsigned. Average and LP are rejected by the dispatcher; they need a
// float accumulator and are not a quantized-max.
template <typename T>
__global__ void pool_max_int_kernel(const T* __restrict__ input,
                                    T* __restrict__ output,
                                    int64_t* __restrict__ indices,
                                    int spatial_rank,
                                    int64_t N, int64_t C,
                                    int64_t in0, int64_t in1, int64_t in2,
                                    int64_t out0, int64_t out1, int64_t out2,
                                    int64_t k0, int64_t k1, int64_t k2,
                                    int64_t s0, int64_t s1, int64_t s2,
                                    int64_t p0, int64_t p1, int64_t p2,
                                    int64_t d0, int64_t d1, int64_t d2,
                                    int64_t total_outputs) {
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total_outputs) return;

  int64_t plane = out0 * out1 * out2;
  int64_t channel_stride = plane;
  int64_t batch_stride = C * channel_stride;

  int64_t n = tid / batch_stride;
  int64_t rem = tid - n * batch_stride;
  int64_t c = rem / channel_stride;
  rem -= c * channel_stride;
  int64_t o0 = rem / (out1 * out2);
  int64_t r1 = rem - o0 * (out1 * out2);
  int64_t o1 = r1 / out2;
  int64_t o2 = r1 - o1 * out2;

  int64_t base_in = (n * C + c) * (in0 * in1 * in2);
  int64_t in_stride0 = in1 * in2;
  int64_t in_stride1 = in2;

  int64_t start0 = o0 * s0 - p0;
  int64_t start1 = o1 * s1 - p1;
  int64_t start2 = o2 * s2 - p2;

  bool found = false;
  T best = 0;
  int64_t best_idx = -1;

  for (int64_t i0 = 0; i0 < k0; ++i0) {
    int64_t x0 = start0 + i0 * d0;
    if (x0 < 0 || x0 >= in0) continue;
    for (int64_t i1 = 0; i1 < k1; ++i1) {
      int64_t x1 = start1 + i1 * d1;
      if (x1 < 0 || x1 >= in1) continue;
      for (int64_t i2 = 0; i2 < k2; ++i2) {
        int64_t x2 = start2 + i2 * d2;
        if (x2 < 0 || x2 >= in2) continue;

        int64_t in_off = x0 * in_stride0 + x1 * in_stride1 + x2;
        int64_t flat = base_in + in_off;
        T v = input[flat];
        if (!found || v > best) {
          found = true;
          best = v;
          best_idx = flat;
        }
      }
    }
  }

  output[tid] = best;
  if (indices) indices[tid] = best_idx;
  (void)spatial_rank;
  (void)N;
}

template <typename T>
static int launch_max_int(hipStream_t stream, const void* input, void* output,
                          void* indices, int spatial_rank,
                          int64_t N, int64_t C,
                          int64_t in0, int64_t in1, int64_t in2,
                          int64_t out0, int64_t out1, int64_t out2,
                          int64_t k0, int64_t k1, int64_t k2,
                          int64_t s0, int64_t s1, int64_t s2,
                          int64_t p0, int64_t p1, int64_t p2,
                          int64_t d0, int64_t d1, int64_t d2) {
  int64_t total = N * C * out0 * out1 * out2;
  if (total <= 0) return 0;
  int block = 256;
  int64_t grid = (total + block - 1) / block;

  // 2x2 and 3x3 windows without indices take the small-window kernels of the
  // float types, which give the same codes: the comparison is exact in float.
  hipError_t small_err = hipSuccess;
  if (trySeparableMaxPool<T, PoolCodeIo<T>>(
          stream, input, output, indices, kPoolMax, N, C, in0, in1, in2, out0,
          out1, out2, k0, k1, k2, s0, s1, p0, p1, p2, d0, d1, &small_err)) {
    if (small_err != hipSuccess)
      fprintf(stderr, "[custom_kernels] hip_pool separable launch failed: %s\n",
              hipGetErrorString(small_err));
    return static_cast<int>(small_err);
  }
  if (trySmallPool<T, PoolCodeIo<T>>(stream, input, output, indices, kPoolMax,
                      /*count_include_pad=*/0, N, C, in0, in1, in2, out0, out1,
                      out2, k0, k1, k2, s0, s1, p0, p1, p2, d0, d1,
                      &small_err)) {
    if (small_err != hipSuccess)
      fprintf(stderr, "[custom_kernels] hip_pool small launch failed: %s\n",
              hipGetErrorString(small_err));
    return static_cast<int>(small_err);
  }

  hipLaunchKernelGGL(pool_max_int_kernel<T>,
                     dim3(static_cast<unsigned>(grid)), dim3(block),
                     0, stream,
                     static_cast<const T*>(input), static_cast<T*>(output),
                     static_cast<int64_t*>(indices),
                     spatial_rank, N, C,
                     in0, in1, in2,
                     out0, out1, out2,
                     k0, k1, k2,
                     s0, s1, s2,
                     p0, p1, p2,
                     d0, d1, d2,
                     total);

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_pool int max launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

} // namespace

extern "C" int hip_pool(void* stream,
                        const void* input,
                        void* output,
                        void* indices,
                        int hip_dtype,
                        int mode,
                        int spatial_rank,
                        int64_t N, int64_t C,
                        int64_t in_d0, int64_t in_d1, int64_t in_d2,
                        int64_t out_d0, int64_t out_d1, int64_t out_d2,
                        int64_t k0, int64_t k1, int64_t k2,
                        int64_t s0, int64_t s1, int64_t s2,
                        int64_t p0, int64_t p1, int64_t p2,
                        int64_t dil0, int64_t dil1, int64_t dil2,
                        int count_include_pad,
                        int p) {
  if (spatial_rank < 1 || spatial_rank > 3) {
    fprintf(stderr,
            "[custom_kernels] hip_pool: unsupported spatial_rank=%d\n",
            spatial_rank);
    return -1;
  }
  if (mode != kPoolAverage && mode != kPoolMax && mode != kPoolLp) {
    fprintf(stderr, "[custom_kernels] hip_pool: unsupported mode=%d\n", mode);
    return -1;
  }

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);

  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_pool: mode=%d dtype=%d spatial_rank=%d "
      "N=%lld C=%lld in=[%lld,%lld,%lld] out=[%lld,%lld,%lld] "
      "k=[%lld,%lld,%lld] s=[%lld,%lld,%lld] p=[%lld,%lld,%lld] "
      "d=[%lld,%lld,%lld] count_include_pad=%d p=%d indices=%s\n",
      mode, hip_dtype, spatial_rank, (long long)N, (long long)C,
      (long long)in_d0, (long long)in_d1, (long long)in_d2,
      (long long)out_d0, (long long)out_d1, (long long)out_d2,
      (long long)k0, (long long)k1, (long long)k2,
      (long long)s0, (long long)s1, (long long)s2,
      (long long)p0, (long long)p1, (long long)p2,
      (long long)dil0, (long long)dil1, (long long)dil2,
      count_include_pad, p, indices ? "yes" : "null");

  switch (hip_dtype) {
    case HIP_DTYPE_FLOAT32:
      return launch<float>(hip_stream, input, output, indices, mode,
                           count_include_pad, p, spatial_rank,
                           N, C, in_d0, in_d1, in_d2,
                           out_d0, out_d1, out_d2,
                           k0, k1, k2, s0, s1, s2,
                           p0, p1, p2, dil0, dil1, dil2);
    case HIP_DTYPE_FLOAT16:
      return launch<__half>(hip_stream, input, output, indices, mode,
                            count_include_pad, p, spatial_rank,
                            N, C, in_d0, in_d1, in_d2,
                            out_d0, out_d1, out_d2,
                            k0, k1, k2, s0, s1, s2,
                            p0, p1, p2, dil0, dil1, dil2);
    case HIP_DTYPE_BFLOAT16:
      return launch<hip_bfloat16>(hip_stream, input, output, indices, mode,
                                  count_include_pad, p, spatial_rank, N, C,
                                  in_d0, in_d1, in_d2,
                                  out_d0, out_d1, out_d2,
                                  k0, k1, k2, s0, s1, s2,
                                  p0, p1, p2, dil0, dil1, dil2);
    case HIP_DTYPE_FLOAT64:
      return launch<double>(hip_stream, input, output, indices, mode,
                            count_include_pad, p, spatial_rank,
                            N, C, in_d0, in_d1, in_d2,
                            out_d0, out_d1, out_d2,
                            k0, k1, k2, s0, s1, s2,
                            p0, p1, p2, dil0, dil1, dil2);
    case HIP_DTYPE_INT8:
    case HIP_DTYPE_UINT8:
    case HIP_DTYPE_INT16:
    case HIP_DTYPE_UINT16: {
      if (mode != kPoolMax) {
        fprintf(stderr,
                "[custom_kernels] hip_pool: i8/ui8/i16/ui16 only supported "
                "for MaxPool (mode=%d)\n",
                mode);
        return -1;
      }
      if (hip_dtype == HIP_DTYPE_UINT16)
        return launch_max_int<uint16_t>(
            hip_stream, input, output, indices, spatial_rank,
            N, C, in_d0, in_d1, in_d2,
            out_d0, out_d1, out_d2,
            k0, k1, k2, s0, s1, s2,
            p0, p1, p2, dil0, dil1, dil2);
      if (hip_dtype == HIP_DTYPE_INT16)
        return launch_max_int<int16_t>(
            hip_stream, input, output, indices, spatial_rank,
            N, C, in_d0, in_d1, in_d2,
            out_d0, out_d1, out_d2,
            k0, k1, k2, s0, s1, s2,
            p0, p1, p2, dil0, dil1, dil2);
      if (hip_dtype == HIP_DTYPE_UINT8)
        return launch_max_int<uint8_t>(
            hip_stream, input, output, indices, spatial_rank,
            N, C, in_d0, in_d1, in_d2,
            out_d0, out_d1, out_d2,
            k0, k1, k2, s0, s1, s2,
            p0, p1, p2, dil0, dil1, dil2);
      return launch_max_int<int8_t>(
          hip_stream, input, output, indices, spatial_rank,
          N, C, in_d0, in_d1, in_d2,
          out_d0, out_d1, out_d2,
          k0, k1, k2, s0, s1, s2,
          p0, p1, p2, dil0, dil1, dil2);
    }
    default:
      fprintf(stderr,
              "[custom_kernels] hip_pool: unsupported dtype=%d\n",
              hip_dtype);
      return -1;
  }
}

// The pool with quantized I/O: `input` and `output` hold codes of hip_dtype
// (8- or 16-bit), which the float kernels above dequantize and quantize with
// `io`. Every mode, no argmax indices.
extern "C" int hip_pool_qdq(void* stream, const void* input, void* output,
                            int hip_dtype, int mode, int spatial_rank,
                            int64_t N, int64_t C,
                            int64_t in_d0, int64_t in_d1, int64_t in_d2,
                            int64_t out_d0, int64_t out_d1, int64_t out_d2,
                            int64_t k0, int64_t k1, int64_t k2,
                            int64_t s0, int64_t s1, int64_t s2,
                            int64_t p0, int64_t p1, int64_t p2,
                            int64_t dil0, int64_t dil1, int64_t dil2,
                            int count_include_pad, int p,
                            const hip_qdq_io_t* io) {
  if (spatial_rank < 1 || spatial_rank > 3 ||
      (mode != kPoolAverage && mode != kPoolMax && mode != kPoolLp) || !io ||
      !(io->in_scale > 0.0f) || !(io->out_scale > 0.0f)) {
    fprintf(stderr,
            "[custom_kernels] hip_pool_qdq: unsupported spatial_rank=%d, "
            "mode=%d or parameters\n",
            spatial_rank, mode);
    return -1;
  }
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  int rc = hip_qdq_dispatch(hip_dtype, [&](auto tag) {
    using T = typename decltype(tag)::type;
    return launch<T>(hip_stream, input, output, nullptr, mode,
                     count_include_pad, p, spatial_rank, N, C, in_d0, in_d1,
                     in_d2, out_d0, out_d1, out_d2, k0, k1, k2, s0, s1, s2, p0,
                     p1, p2, dil0, dil1, dil2, *io);
  });
  if (rc == -1)
    fprintf(stderr, "[custom_kernels] hip_pool_qdq: unsupported dtype=%d\n",
            hip_dtype);
  return rc;
}

// =============================================================================
// Channels-last tiling pool: KxK stride-K windows over [N, H, W, C]
// =============================================================================
//
// The window's K * K elements of a channel are C apart, so the V = 16 /
// sizeof(T) channels of a group are one 16-byte load per window position and
// the group's results one 16-byte store: no de-interleave inside a row. The
// reduction is that of pool_tile_vec_kernel, in the same order (rows, then
// columns), so the values equal the channels-first kernel's.

namespace {

struct TileNhwcShape {
  int H, W, C, OH, OW;
  int cgroups; // channel groups (vector kernel) or channels (scalar kernel)
  int groups;  // N * OH * OW * cgroups
};

// One thread per output pixel and group of V channels. The host checks that C
// is a multiple of V and that both buffers are 16-byte aligned.
template <typename T, int K, typename IO>
__global__ void __launch_bounds__(kSmallBlock)
pool_tile_nhwc_vec_kernel(const T* __restrict__ input, T* __restrict__ output,
                          int mode, TileNhwcShape s, typename IO::Params io) {
  constexpr int V = 16 / sizeof(T);
  const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (g >= s.groups) return;
  const int cg = g % s.cgroups;
  int t = g / s.cgroups;
  const int ow = t % s.OW;
  t /= s.OW;
  const int oh = t % s.OH;
  const int n = t / s.OH;
  const T* p = input +
               ((static_cast<size_t>(n) * s.H + K * oh) * s.W + K * ow) * s.C +
               cg * V;
  alignas(16) T a[K * K][V];
#pragma unroll
  for (int r = 0; r < K; ++r)
#pragma unroll
    for (int c = 0; c < K; ++c)
      *reinterpret_cast<uint4*>(a[r * K + c]) = *reinterpret_cast<const uint4*>(
          p + (static_cast<size_t>(r) * s.W + c) * s.C);
  alignas(16) T res[V];
#pragma unroll
  for (int v = 0; v < V; ++v) {
    // As pool_tile_vec_kernel: max starts from -FLT_MAX.
    float best = -FLT_MAX, sum = 0.0f;
#pragma unroll
    for (int e = 0; e < K * K; ++e) {
      const float x = IO::load(a[e][v], io);
      best = fmaxf(best, x);
      sum += x;
    }
    res[v] = IO::store(mode == kPoolMax ? best : sum * (1.0f / (K * K)), io);
  }
  *reinterpret_cast<uint4*>(
      output + ((static_cast<size_t>(n) * s.OH + oh) * s.OW + ow) * s.C +
      cg * V) = *reinterpret_cast<const uint4*>(res);
}

// One thread per output element: any C and any alignment.
template <typename T, int K, typename IO>
__global__ void __launch_bounds__(kSmallBlock)
pool_tile_nhwc_kernel(const T* __restrict__ input, T* __restrict__ output,
                      int mode, TileNhwcShape s, typename IO::Params io) {
  const int g = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (g >= s.groups) return;
  const int ch = g % s.cgroups;
  int t = g / s.cgroups;
  const int ow = t % s.OW;
  t /= s.OW;
  const int oh = t % s.OH;
  const int n = t / s.OH;
  const T* p = input +
               ((static_cast<size_t>(n) * s.H + K * oh) * s.W + K * ow) * s.C +
               ch;
  float best = -FLT_MAX, sum = 0.0f;
#pragma unroll
  for (int r = 0; r < K; ++r)
#pragma unroll
    for (int c = 0; c < K; ++c) {
      const float x = IO::load(p[(static_cast<size_t>(r) * s.W + c) * s.C], io);
      best = fmaxf(best, x);
      sum += x;
    }
  output[((static_cast<size_t>(n) * s.OH + oh) * s.OW + ow) * s.C + ch] =
      IO::store(mode == kPoolMax ? best : sum * (1.0f / (K * K)), io);
}

template <typename T, int K>
static int launchTileNhwc(hipStream_t stream, const void* input, void* output,
                          int mode, int64_t N, int64_t H, int64_t W,
                          int64_t C) {
  using IO = PoolIo<T>;
  constexpr int V = 16 / sizeof(T);
  const int64_t OH = H / K, OW = W / K;
  const bool vec = C % V == 0 && reinterpret_cast<uintptr_t>(input) % 16 == 0 &&
                   reinterpret_cast<uintptr_t>(output) % 16 == 0;
  const int64_t cgroups = vec ? C / V : C;
  const int64_t groups = N * OH * OW * cgroups;
  if (groups <= 0) return 0;
  if (N * H * W * C > INT32_MAX || groups > INT32_MAX) return -1;
  TileNhwcShape s{};
  s.H = static_cast<int>(H);
  s.W = static_cast<int>(W);
  s.C = static_cast<int>(C);
  s.OH = static_cast<int>(OH);
  s.OW = static_cast<int>(OW);
  s.cgroups = static_cast<int>(cgroups);
  s.groups = static_cast<int>(groups);
  const dim3 grid(static_cast<unsigned>((groups + kSmallBlock - 1) / kSmallBlock));
  (void)hipGetLastError();
  if (vec)
    hipLaunchKernelGGL((pool_tile_nhwc_vec_kernel<T, K, IO>), grid,
                       dim3(kSmallBlock), 0, stream,
                       static_cast<const T*>(input), static_cast<T*>(output),
                       mode, s, PoolIoParams<T>{});
  else
    hipLaunchKernelGGL((pool_tile_nhwc_kernel<T, K, IO>), grid,
                       dim3(kSmallBlock), 0, stream,
                       static_cast<const T*>(input), static_cast<T*>(output),
                       mode, s, PoolIoParams<T>{});
  return static_cast<int>(hipGetLastError());
}

template <typename T>
static int launchTileNhwcK(hipStream_t stream, const void* input, void* output,
                           int mode, int64_t N, int64_t H, int64_t W, int64_t C,
                           int64_t K) {
  if (K == 2) return launchTileNhwc<T, 2>(stream, input, output, mode, N, H, W, C);
  return launchTileNhwc<T, 4>(stream, input, output, mode, N, H, W, C);
}

} // namespace

extern "C" int hip_pool_tile_nhwc(void* stream, const void* input, void* output,
                                  int hip_dtype, int mode, int64_t N, int64_t H,
                                  int64_t W, int64_t C, int64_t K) {
  if ((mode != kPoolAverage && mode != kPoolMax) || (K != 2 && K != 4) ||
      N <= 0 || C <= 0 || H <= 0 || W <= 0 || H % K != 0 || W % K != 0) {
    fprintf(stderr,
            "[custom_kernels] hip_pool_tile_nhwc: unsupported mode=%d, K=%lld "
            "or extents\n",
            mode, (long long)K);
    return -1;
  }
  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  int rc;
  switch (hip_dtype) {
    case HIP_DTYPE_FLOAT32:
      rc = launchTileNhwcK<float>(hip_stream, input, output, mode, N, H, W, C, K);
      break;
    case HIP_DTYPE_FLOAT16:
      rc = launchTileNhwcK<__half>(hip_stream, input, output, mode, N, H, W, C, K);
      break;
    case HIP_DTYPE_BFLOAT16:
      rc = launchTileNhwcK<hip_bfloat16>(hip_stream, input, output, mode, N, H, W,
                                         C, K);
      break;
    default:
      fprintf(stderr, "[custom_kernels] hip_pool_tile_nhwc: unsupported dtype=%d\n",
              hip_dtype);
      return -1;
  }
  if (rc != 0)
    fprintf(stderr, "[custom_kernels] hip_pool_tile_nhwc: launch failed (%d)\n", rc);
  return rc;
}
