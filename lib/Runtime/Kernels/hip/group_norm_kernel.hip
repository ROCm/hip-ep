/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * com.microsoft GroupNorm. Mean and variance are computed in FP32 (FP64 for
 * f64) over each (n, group), then the per-channel affine and an optional
 * epilogue are applied: y = act(d * a + b + residual), act being none, SiLU,
 * ReLU or LeakyReLU (HIP_GROUP_NORM_ACT_*).
 *
 * channels_last 0: (N, C, spatial). channels_last 1: (N, spatial, C).
 *
 * Channels-first groups that fit in the registers of one block (up to
 * kRowThreads * kRowMaxChunks vectors) use a single kernel, gn_row: the block
 * loads its group once, reduces it in registers, and writes the output.
 *
 * Larger groups use a split reduction so that the grid fills the device even
 * when N * groups is small:
 *
 *   stats:    grid of (channel block, pixel block) tiles. Each block reduces
 *             its tile to one (mean, M2, count) partial per group it covers.
 *   finalize: one block per (n, group) merges its partials in a fixed order
 *             (Chan's parallel variance) into (mean, inv_std).
 *   apply:    a second, vectorized read that normalizes, applies gamma/beta
 *             and the epilogue. The grid is one vector per thread.
 *             Channels-last keeps the statistics grid for a short pixel walk.
 *
 * Every stage carries a mean and a sum of squared deviations (M2), never a
 * raw sum of squares, so the variance does not cancel when |mean| >> stddev.
 *
 * No step uses atomics, so the output is bitwise deterministic for a given
 * device and workspace size. Small groups, and calls without a big enough
 * workspace, use a fused kernel with one block per (n, group).
 *
 * Launch sizes come from the device's reported unit count and the shape; there
 * are no per-architecture tables.
 *
 * Quantized I/O (hip_group_norm_qdq): the input and the output hold 8- or
 * 16-bit codes, dequantized as they are read and quantized as they are
 * written (hip_qdq_io.h), while scale and bias stay fp32. The kernels are
 * templates over the element type T of the tensor and P of scale and bias;
 * the float entries use P = T. Codes take the split and the fused paths, with
 * no residual.
 */

#include "hip_custom_kernels.h"
#include "debug_log.h"
#include "hip_qdq_io.h"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace {

constexpr int kBlock = 256;
// Below this many elements per group the fused kernel's launch saving beats
// the parallelism of the split path. HIPDNN_EP_GROUPNORM_SPLIT_SIZE overrides
// it.
constexpr int64_t kMinSplitCount = 16384;
// The split targets this many rounds of the blocks a unit (a CU, or a WGP on
// RDNA) holds at once, so a unit that finishes its first round early still
// has work.
constexpr int64_t kResidentRounds = 2;
// Each thread should stream at least this many vectors per split block.
constexpr int64_t kMinVectorsPerThread = 4;
// Partials per group. Bounds the workspace and the finalize merge length.
constexpr int64_t kMaxPartials = 1024;
constexpr size_t kWorkspaceAlign = 256;
// gn_row: at most kRowThreads threads, each holding up to kRowMaxChunks
// vectors of the group in registers.
constexpr int kRowThreads = 512;
constexpr int kRowMaxChunks = 8;
constexpr int kRowMinThreads = 64;

template <typename T> struct GroupNormTraits;

template <> struct GroupNormTraits<float> {
  using Compute = float;
  __device__ static inline Compute load(float v) { return v; }
  __device__ static inline float store(Compute v) { return v; }
  __device__ static inline Compute rsqrt_fn(Compute v) { return rsqrtf(v); }
  __device__ static inline Compute exp_fn(Compute v) { return expf(v); }
};

template <> struct GroupNormTraits<__half> {
  using Compute = float;
  __device__ static inline Compute load(__half v) { return __half2float(v); }
  __device__ static inline __half store(Compute v) { return __float2half(v); }
  __device__ static inline Compute rsqrt_fn(Compute v) { return rsqrtf(v); }
  __device__ static inline Compute exp_fn(Compute v) { return expf(v); }
};

template <> struct GroupNormTraits<__hip_bfloat16> {
  using Compute = float;
  __device__ static inline Compute load(__hip_bfloat16 v) {
    return __bfloat162float(v);
  }
  __device__ static inline __hip_bfloat16 store(Compute v) {
    return __float2bfloat16(v);
  }
  __device__ static inline Compute rsqrt_fn(Compute v) { return rsqrtf(v); }
  __device__ static inline Compute exp_fn(Compute v) { return expf(v); }
};

template <> struct GroupNormTraits<double> {
  using Compute = double;
  __device__ static inline Compute load(double v) { return v; }
  __device__ static inline double store(Compute v) { return v; }
  __device__ static inline Compute rsqrt_fn(Compute v) { return rsqrt(v); }
  __device__ static inline Compute exp_fn(Compute v) { return exp(v); }
};

// An element H whose epilogue stands for a separate Add or LeakyRelu. Those
// ops read their operand from a tensor of H, so the epilogue rounds to H
// where that tensor was (see applyAffine). It is a type of its own, with H's
// layout, so these epilogues get their own kernel instantiations and the
// kernels of every other norm are the code they were without them.
template <typename H> struct RoundedEpilogue {
  H v;
};

template <typename H> struct GroupNormTraits<RoundedEpilogue<H>> {
  using Base = GroupNormTraits<H>;
  using Compute = typename Base::Compute;
  __device__ static inline Compute load(RoundedEpilogue<H> e) {
    return Base::load(e.v);
  }
  __device__ static inline RoundedEpilogue<H> store(Compute v) {
    return RoundedEpilogue<H>{Base::store(v)};
  }
  __device__ static inline Compute round(Compute v) {
    return Base::load(Base::store(v));
  }
  __device__ static inline Compute rsqrt_fn(Compute v) {
    return Base::rsqrt_fn(v);
  }
  __device__ static inline Compute exp_fn(Compute v) { return Base::exp_fn(v); }
};

template <typename Tr> constexpr bool kRoundsEpilogue = false;
template <typename H>
constexpr bool kRoundsEpilogue<GroupNormTraits<RoundedEpilogue<H>>> = true;

// Quantized codes are normalized in fp32. The codes themselves go through
// GnIo; these supply the arithmetic.
struct GnQuantizedMath {
  using Compute = float;
  __device__ static inline Compute rsqrt_fn(Compute v) { return rsqrtf(v); }
  __device__ static inline Compute exp_fn(Compute v) { return expf(v); }
};
template <> struct GroupNormTraits<int8_t> : GnQuantizedMath {};
template <> struct GroupNormTraits<uint8_t> : GnQuantizedMath {};
template <> struct GroupNormTraits<int16_t> : GnQuantizedMath {};
template <> struct GroupNormTraits<uint16_t> : GnQuantizedMath {};

// Element I/O of the tensor: the conversions of GroupNormTraits for the float
// types (f64 stays f64), dequantize / quantize for the codes.
template <typename T> struct GnIo {
  using Params = HipNoQdqIo;
  using A = typename GroupNormTraits<T>::Compute;
  __device__ static inline A load(T v, const Params &) {
    return GroupNormTraits<T>::load(v);
  }
  __device__ static inline T store(A v, const Params &) {
    return GroupNormTraits<T>::store(v);
  }
};
template <> struct GnIo<int8_t> : HipKernelIo<int8_t> {};
template <> struct GnIo<uint8_t> : HipKernelIo<uint8_t> {};
template <> struct GnIo<int16_t> : HipKernelIo<int16_t> {};
template <> struct GnIo<uint16_t> : HipKernelIo<uint16_t> {};
template <typename T> using GnIoParams = typename GnIo<T>::Params;

template <typename T, int V> struct alignas(sizeof(T) * V) GnVec {
  T v[V];
};

template <typename T> struct Epilogue {
  const T *residual; // same layout as the output; null for none
  int activation;
  float alpha;
};

// `d` is x - mean. Folding the mean into the bias instead (x * a + b) cancels
// two terms of size |mean| * a, which costs accuracy when |mean| >> stddev.
// `r` is the residual element, or -0 when there is none: y + -0 is y for
// every y, where y + +0 turns a -0 norm into +0.
//
// A RoundedEpilogue element rounds the norm before the residual is added and
// the sum before the LeakyRelu slope, which is where the separate ops read a
// stored tensor. Without it a residual that cancels the norm leaves the bits
// the element cannot hold (fp16: 1000.082 + -1000 gives 0.082, not the 0 of
// the two ops). Relu commutes with the rounding.
//
// Relu is hip.max(y, +0), which keeps y only where y > 0: a NaN or -0 sum
// gives +0, as it does from the separate op.
template <typename Tr>
__device__ inline typename Tr::Compute
applyAffine(typename Tr::Compute d, typename Tr::Compute a,
            typename Tr::Compute b, typename Tr::Compute r, int activation,
            float alpha) {
  using A = typename Tr::Compute;
  if constexpr (kRoundsEpilogue<Tr>) {
    A y = Tr::round(d * a + b) + r;
    if (activation == HIP_GROUP_NORM_ACT_RELU)
      return y > A(0) ? y : A(0);
    if (activation == HIP_GROUP_NORM_ACT_LEAKY_RELU) {
      y = Tr::round(y);
      return y < A(0) ? A(alpha) * y : y;
    }
    return y;
  } else {
    A y = d * a + b + r;
    switch (activation) {
    case HIP_GROUP_NORM_ACT_SILU:
      return y / (A(1) + Tr::exp_fn(-y));
    case HIP_GROUP_NORM_ACT_RELU:
      return y > A(0) ? y : A(0);
    case HIP_GROUP_NORM_ACT_LEAKY_RELU:
      return y < A(0) ? A(alpha) * y : y;
    default:
      return y;
    }
  }
}

// Loads V residual elements, or -0 (see applyAffine) when there is no
// residual. Quantized codes never have one.
template <typename T, int V>
__device__ inline void loadResidual(const T *r, int64_t offset,
                                    typename GroupNormTraits<T>::Compute (&out)[V]) {
  using Tr = GroupNormTraits<T>;
  using A = typename Tr::Compute;
  if constexpr (std::is_integral_v<T>) {
#pragma unroll
    for (int k = 0; k < V; ++k)
      out[k] = -A(0);
  } else {
    if (!r) {
#pragma unroll
      for (int k = 0; k < V; ++k)
        out[k] = -A(0);
      return;
    }
    GnVec<T, V> v = *reinterpret_cast<const GnVec<T, V> *>(r + offset);
#pragma unroll
    for (int k = 0; k < V; ++k)
      out[k] = Tr::load(v.v[k]);
  }
}

// One residual element, or -0.
template <typename T>
__device__ inline typename GroupNormTraits<T>::Compute
loadResidualAt(const T *r, int64_t offset) {
  using A = typename GroupNormTraits<T>::Compute;
  if constexpr (std::is_integral_v<T>) {
    return -A(0);
  } else {
    return r ? GroupNormTraits<T>::load(r[offset]) : -A(0);
  }
}

// Chan et al. merge of (count, mean, M2) running statistics.
template <typename Mean, typename A>
__device__ inline void chanMerge(int64_t &n, Mean &mean, A &m2, int64_t nb,
                                 Mean meanb, A m2b) {
  if (nb == 0)
    return;
  if (n == 0) {
    n = nb;
    mean = meanb;
    m2 = m2b;
    return;
  }
  int64_t total = n + nb;
  Mean meanDelta = meanb - mean;
  A delta = static_cast<A>(meanDelta);
  A fb = A(nb) / A(total);
  mean += meanDelta * (Mean(nb) / Mean(total));
  m2 += m2b + delta * delta * A(n) * fb;
  n = total;
}

// sum += step, and the addition's rounding error into comp (two-sum). The
// kernels build with -ffp-contract=fast; contraction stays off here so the
// additions are not fused with the multiply that produced `step`, which would
// make comp miss part of the error.
template <typename A>
__device__ inline void twoSumInto(A &sum, A &comp, A step) {
#pragma clang fp contract(off)
  const A s = sum + step;
  const A back = s - sum;
  comp += (sum - (s - back)) + (step - back);
  sum = s;
}

// Per-thread Welford statistics, one update per loaded vector: the vector's
// own mean and M2 are exact (two passes over registers), then merged. M2 is
// a sum of squared deviations throughout, so no step subtracts two large
// sums and the variance stays accurate for any |mean| / stddev, even when
// the shift is an outlier. Values are taken relative to the thread's first
// value so the running mean stays small. The running mean carries a
// compensation term (two-sum), so an outlier shift does not lose the mean
// to cancellation; it costs a few adds per vector, where a double running
// mean costs FP64 work per vector at a small fraction of the FP32 rate. Only
// absoluteMean(), once per thread, adds the shift back in double.
template <typename A> struct WelfordAcc {
  int64_t count = 0;
  A shift = A(0);
  A mean = A(0);      // relative to shift
  A meanComp = A(0);  // rounding error of `mean`
  A m2 = A(0);

  template <int V> __device__ inline void add(const A (&v)[V]) {
    if (count == 0)
      shift = v[0];
    A d[V];
    A s = A(0);
#pragma unroll
    for (int k = 0; k < V; ++k) {
      d[k] = v[k] - shift;
      s += d[k];
    }
    const A vm = s * (A(1) / A(V));
    A q = A(0);
#pragma unroll
    for (int k = 0; k < V; ++k) {
      const A e = d[k] - vm;
      q += e * e;
    }
    if (count == 0) {
      count = V;
      mean = vm;
      m2 = q;
      return;
    }
    const int64_t total = count + V;
    const A delta = vm - (mean + meanComp);
    const A fb = A(V) / A(total);
    twoSumInto(mean, meanComp, delta * fb);
    m2 += q + delta * delta * A(count) * fb;
    count = total;
  }
  __device__ inline A absoluteMean() const {
    return static_cast<A>(static_cast<double>(shift) +
                          static_cast<double>(mean) +
                          static_cast<double>(meanComp));
  }
};

// Deterministic tree merge of per-thread (count, mean, M2) in shared memory.
// The result is in slot 0. blockDim.x must be a power of two.
template <typename A>
__device__ inline void blockChanReduce(int64_t *sCount, A *sMean, A *sM2) {
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      int64_t n = sCount[threadIdx.x];
      A mean = sMean[threadIdx.x];
      A m2 = sM2[threadIdx.x];
      int o = threadIdx.x + stride;
      chanMerge(n, mean, m2, sCount[o], sMean[o], sM2[o]);
      sCount[threadIdx.x] = n;
      sMean[threadIdx.x] = mean;
      sM2[threadIdx.x] = m2;
    }
    __syncthreads();
  }
}

template <typename A> struct Partials {
  A *mean;
  A *m2;
  int64_t *count;
  A *stats; // [N * groups][2] = {mean, inv_std}
};

// Channels-last tiling. A block is tx x ty threads: tx threads cover V
// channels each, ty threads stride over the block's pixel range. A channel
// block holds groupsPerBlock whole groups, or, when one group is wider than a
// block (subBlocks > 1), one slice of a group. Grid x = n * channelBlocks + cb,
// y = pixel block. Partials per group = subBlocks * gridDim.y.
struct NhwcTile {
  int channelsPerGroup;
  int tx;
  int groupsPerBlock;
  int subBlocks;
  int channelBlocks;
  int64_t pixelsPerBlock;
};

struct NhwcLane {
  int64_t n;
  int64_t firstGroup; // first group of the channel block
  int groupsHere;     // whole groups in the block (1 for a slice)
  int sub;            // slice of the group (0 unless subBlocks > 1)
  int lx, ly, ty;
  int64_t c0; // first channel of this thread
  bool active;
};

template <int V>
__device__ inline NhwcLane nhwcLane(const NhwcTile &t, int64_t groups) {
  NhwcLane l;
  l.lx = threadIdx.x % t.tx;
  l.ly = threadIdx.x / t.tx;
  l.ty = blockDim.x / t.tx;
  l.n = blockIdx.x / t.channelBlocks;
  const int cb = blockIdx.x - static_cast<int>(l.n) * t.channelBlocks;
  const int threadsPerGroup = t.channelsPerGroup / V;
  int lane; // vector index within the first group
  if (t.subBlocks > 1) {
    l.firstGroup = cb / t.subBlocks;
    l.sub = cb - static_cast<int>(l.firstGroup) * t.subBlocks;
    l.groupsHere = 1;
    lane = l.sub * t.tx + l.lx;
    l.active = lane < threadsPerGroup;
  } else {
    l.firstGroup = static_cast<int64_t>(cb) * t.groupsPerBlock;
    l.sub = 0;
    l.groupsHere = static_cast<int>(
        std::min<int64_t>(t.groupsPerBlock, groups - l.firstGroup));
    lane = l.lx;
    l.active = lane < l.groupsHere * threadsPerGroup;
  }
  l.c0 = l.firstGroup * t.channelsPerGroup + int64_t(lane) * V;
  return l;
}

template <typename T, int V>
__global__ void __launch_bounds__(kBlock)
    gn_stats_nhwc(const T *__restrict__ x, Partials<typename GroupNormTraits<T>::Compute> p,
                  int64_t channels, int64_t spatial, int64_t groups,
                  NhwcTile t, GnIoParams<T> io) {
  using Tr = GroupNormTraits<T>;
  using A = typename Tr::Compute;
  __shared__ int64_t sCount[kBlock];
  __shared__ A sMean[kBlock];
  __shared__ A sM2[kBlock];

  const NhwcLane l = nhwcLane<V>(t, groups);
  const int pb = blockIdx.y;
  const int64_t p0 = int64_t(pb) * t.pixelsPerBlock;
  const int64_t p1 = std::min(spatial, p0 + t.pixelsPerBlock);

  WelfordAcc<A> acc;
  if (l.active) {
    const T *ptr = x + (l.n * spatial + p0 + l.ly) * channels + l.c0;
    const int64_t step = int64_t(l.ty) * channels;
    for (int64_t px = p0 + l.ly; px < p1; px += l.ty, ptr += step) {
      GnVec<T, V> v = *reinterpret_cast<const GnVec<T, V> *>(ptr);
      A f[V];
#pragma unroll
      for (int k = 0; k < V; ++k)
        f[k] = GnIo<T>::load(v.v[k], io);
      acc.add(f);
    }
  }
  const int tid = threadIdx.x;
  sCount[tid] = acc.count;
  sMean[tid] = acc.absoluteMean();
  sM2[tid] = acc.m2;
  __syncthreads();

  if (tid < l.groupsHere) {
    const int span = t.subBlocks > 1 ? t.tx : t.channelsPerGroup / V;
    int64_t cnt = 0;
    A gm = A(0), gm2 = A(0);
    for (int yy = 0; yy < l.ty; ++yy)
      for (int xx = tid * span; xx < (tid + 1) * span; ++xx) {
        int e = yy * t.tx + xx;
        chanMerge(cnt, gm, gm2, sCount[e], sMean[e], sM2[e]);
      }
    int64_t slot =
        ((l.n * groups + l.firstGroup + tid) * t.subBlocks + l.sub) *
            gridDim.y +
        pb;
    p.mean[slot] = gm;
    p.m2[slot] = gm2;
    p.count[slot] = cnt;
  }
}

// Channels-first stats. A group is one contiguous range of
// channelsPerGroup * spatial elements. Grid x = n * groups + g, y = chunk.
template <typename T, int V>
__global__ void __launch_bounds__(kBlock)
    gn_stats_nchw(const T *__restrict__ x, Partials<typename GroupNormTraits<T>::Compute> p,
                  int64_t groupSize, int64_t chunk, GnIoParams<T> io) {
  using Tr = GroupNormTraits<T>;
  using A = typename Tr::Compute;
  __shared__ int64_t sCount[kBlock];
  __shared__ A sMean[kBlock];
  __shared__ A sM2[kBlock];

  const int64_t ng = blockIdx.x;
  const int pb = blockIdx.y;
  const int64_t start = int64_t(pb) * chunk;
  const int64_t end = std::min(groupSize, start + chunk);
  const T *base = x + ng * groupSize;

  WelfordAcc<A> acc;
  for (int64_t i = start + int64_t(threadIdx.x) * V; i < end;
       i += int64_t(blockDim.x) * V) {
    GnVec<T, V> v = *reinterpret_cast<const GnVec<T, V> *>(base + i);
    A f[V];
#pragma unroll
    for (int k = 0; k < V; ++k)
      f[k] = GnIo<T>::load(v.v[k], io);
    acc.add(f);
  }
  sCount[threadIdx.x] = acc.count;
  sMean[threadIdx.x] = acc.absoluteMean();
  sM2[threadIdx.x] = acc.m2;
  __syncthreads();
  blockChanReduce(sCount, sMean, sM2);

  if (threadIdx.x == 0) {
    int64_t slot = ng * gridDim.y + pb;
    p.mean[slot] = sMean[0];
    p.m2[slot] = sM2[0];
    p.count[slot] = sCount[0];
  }
}

// Merges group ng's partials into (mean, inv_std) in a fixed order: each
// thread merges a strided subset, then a tree merge combines the threads.
// Every block that calls it for the same group gets bitwise-identical
// statistics.
template <typename A>
__device__ inline void mergePartials(const Partials<A> &p, int partialsPerGroup,
                                     int64_t ng, float epsilon, A &mean,
                                     A &invStd) {
  __shared__ int64_t sCount[kBlock];
  __shared__ A sMean[kBlock];
  __shared__ A sM2[kBlock];
  int64_t cnt = 0;
  A m = A(0), m2 = A(0);
  for (int i = threadIdx.x; i < partialsPerGroup; i += blockDim.x) {
    int64_t slot = ng * partialsPerGroup + i;
    chanMerge(cnt, m, m2, p.count[slot], p.mean[slot], p.m2[slot]);
  }
  sCount[threadIdx.x] = cnt;
  sMean[threadIdx.x] = m;
  sM2[threadIdx.x] = m2;
  __syncthreads();
  blockChanReduce(sCount, sMean, sM2);
  A var = sCount[0] > 0 ? sM2[0] / A(sCount[0]) : A(0);
  mean = sMean[0];
  invStd = A(1) / sqrt(A(epsilon) + var);
}

// Channels-last finalize: one block per (n, group).
template <typename A>
__global__ void __launch_bounds__(kBlock)
    gn_finalize(Partials<A> p, int partialsPerGroup, float epsilon) {
  const int64_t ng = blockIdx.x;
  A mean, invStd;
  mergePartials(p, partialsPerGroup, ng, epsilon, mean, invStd);
  if (threadIdx.x == 0) {
    p.stats[ng * 2] = mean;
    p.stats[ng * 2 + 1] = invStd;
  }
}

// Channels-last apply on the stats grid. Each thread owns V channels and walks
// its pixel rows. Scale and bias stay live across that walk. Short walks use
// this; long walks use gn_apply_nhwc instead.
template <typename T, typename P, int V>
__global__ void __launch_bounds__(kBlock)
    gn_apply_nhwc_tiled(const T *__restrict__ x, const P *__restrict__ scale,
                        const P *__restrict__ bias, T *__restrict__ y,
                        const typename GroupNormTraits<T>::Compute *__restrict__ stats,
                        int64_t channels, int64_t spatial, int64_t groups,
                        NhwcTile t, Epilogue<T> ep, GnIoParams<T> io) {
  using Tr = GroupNormTraits<T>;
  using A = typename Tr::Compute;
  const NhwcLane l = nhwcLane<V>(t, groups);
  if (!l.active)
    return;

  const int64_t c0 = l.c0;
  const int64_t ng = l.n * groups + c0 / t.channelsPerGroup;
  const A mean = stats[ng * 2];
  const A invStd = stats[ng * 2 + 1];
  A a[V], b[V];
#pragma unroll
  for (int k = 0; k < V; ++k) {
    a[k] = GroupNormTraits<P>::load(scale[c0 + k]) * invStd;
    b[k] = GroupNormTraits<P>::load(bias[c0 + k]);
  }

  const int64_t p0 = int64_t(blockIdx.y) * t.pixelsPerBlock;
  const int64_t p1 = std::min(spatial, p0 + t.pixelsPerBlock);
  int64_t offset = (l.n * spatial + p0 + l.ly) * channels + c0;
  const int64_t step = int64_t(l.ty) * channels;
  for (int64_t px = p0 + l.ly; px < p1; px += l.ty, offset += step) {
    GnVec<T, V> v = *reinterpret_cast<const GnVec<T, V> *>(x + offset);
    A r[V];
    loadResidual<T, V>(ep.residual, offset, r);
    GnVec<T, V> o;
#pragma unroll
    for (int k = 0; k < V; ++k)
      o.v[k] = GnIo<T>::store(
          applyAffine<Tr>(GnIo<T>::load(v.v[k], io) - mean, a[k], b[k], r[k],
                          ep.activation, ep.alpha),
          io);
    *reinterpret_cast<GnVec<T, V> *>(y + offset) = o;
  }
}

// Channels-last apply: one V-wide vector per thread. A vector is V consecutive
// channels, so it stays inside one group, and the threads of one row read
// consecutive channels of one pixel. The stats grid is sized for the
// reduction; reusing it on a long spatial axis made every thread loop over
// dozens of pixels. This grid is one row of `ty` pixels per block, and it is
// used only for those long walks. kStride covers a row count that does not
// fit in the device grid.
template <typename T, typename P, int V, bool kStride>
__global__ void __launch_bounds__(kBlock)
    gn_apply_nhwc(const T *__restrict__ x, const P *__restrict__ scale,
                  const P *__restrict__ bias, T *__restrict__ y,
                  const typename GroupNormTraits<T>::Compute *__restrict__ stats,
                  int64_t channels, int64_t spatial, int64_t groups, NhwcTile t,
                  int64_t applyRows, Epilogue<T> ep, GnIoParams<T> io) {
  using Tr = GroupNormTraits<T>;
  using A = typename Tr::Compute;
  const NhwcLane l = nhwcLane<V>(t, groups);
  if (!l.active)
    return;

  const int64_t c0 = l.c0;
  const int64_t ng = l.n * groups + c0 / t.channelsPerGroup;
  const A mean = stats[ng * 2];
  const A invStd = stats[ng * 2 + 1];
  A a[V], b[V];
#pragma unroll
  for (int k = 0; k < V; ++k) {
    a[k] = GroupNormTraits<P>::load(scale[c0 + k]) * invStd;
    b[k] = GroupNormTraits<P>::load(bias[c0 + k]);
  }

  const int64_t rows = kStride ? applyRows : int64_t(blockIdx.y) + 1;
  const int64_t step = kStride ? int64_t(gridDim.y) : int64_t(1);
  for (int64_t row = int64_t(blockIdx.y); row < rows; row += step) {
    const int64_t px = row * l.ty + l.ly;
    if (px >= spatial)
      continue;
    const int64_t offset = (l.n * spatial + px) * channels + c0;
    GnVec<T, V> v = *reinterpret_cast<const GnVec<T, V> *>(x + offset);
    A r[V];
    loadResidual<T, V>(ep.residual, offset, r);
    GnVec<T, V> o;
#pragma unroll
    for (int k = 0; k < V; ++k)
      o.v[k] = GnIo<T>::store(
          applyAffine<Tr>(GnIo<T>::load(v.v[k], io) - mean, a[k], b[k], r[k],
                          ep.activation, ep.alpha),
          io);
    *reinterpret_cast<GnVec<T, V> *>(y + offset) = o;
  }
}

template <typename Tr, typename IndexT>
struct GnRowAffine {
  typename Tr::Compute mean, a, b;
};

template <typename Tr, typename T, typename IndexT>
__device__ inline GnRowAffine<Tr, IndexT>
gnRowAffine(IndexT row, const T *__restrict__ scale, const T *__restrict__ bias,
            const typename Tr::Compute *__restrict__ stats, IndexT channels,
            IndexT groups, IndexT channelsPerGroup) {
  const IndexT n = row / channels;
  const IndexT c = row - n * channels;
  const IndexT ng = n * groups + c / channelsPerGroup;
  // T here is the element type of scale and bias.
  return {stats[ng * 2],
          GroupNormTraits<T>::load(scale[c]) * stats[ng * 2 + 1],
          GroupNormTraits<T>::load(bias[c])};
}

// Channels-first apply: one flat elementwise pass over the N * C * spatial
// values, one V-wide vector per thread and one block per blockDim.x vectors.
// spatial is a multiple of V, so a vector never straddles two (n, c) rows.
// Sizing the grid by the tensor, rather than by rows times chunks, leaves only
// the hardware's own scheduling tail; looping several vectors per thread was
// slower on DRAM-bound shapes. When a row holds at least one block of vectors,
// a block touches at most two rows; their coefficients come from block-uniform
// indices, so each wave loads them once. IndexT is 32-bit when the vector
// count and the grid fit.
template <typename T, typename P, int V, typename IndexT>
__device__ __forceinline__ void
gnApplyNchwBlock(IndexT first, const T *__restrict__ x,
                 const P *__restrict__ scale, const P *__restrict__ bias,
                 T *__restrict__ y,
                 const typename GroupNormTraits<T>::Compute *__restrict__ stats,
                 IndexT rowVecs, IndexT totalVecs, IndexT channels,
                 IndexT groups, IndexT channelsPerGroup, Epilogue<T> ep,
                 const GnIoParams<T> &io) {
  using Tr = GroupNormTraits<T>;
  using A = typename Tr::Compute;
  using Vec = GnVec<T, V>;
  const IndexT i = first + threadIdx.x;

  GnRowAffine<Tr, IndexT> k;
  if (rowVecs >= blockDim.x) {
    const IndexT r0 = first / rowVecs;
    const IndexT rows = totalVecs / rowVecs;
    const GnRowAffine<Tr, IndexT> k0 = gnRowAffine<Tr>(
        r0, scale, bias, stats, channels, groups, channelsPerGroup);
    k = k0;
    if (r0 + 1 < rows && first + blockDim.x > (r0 + 1) * rowVecs) {
      const GnRowAffine<Tr, IndexT> k1 = gnRowAffine<Tr>(
          r0 + 1, scale, bias, stats, channels, groups, channelsPerGroup);
      if (i >= (r0 + 1) * rowVecs)
        k = k1;
    }
  } else {
    if (i >= totalVecs)
      return;
    k = gnRowAffine<Tr>(i / rowVecs, scale, bias, stats, channels, groups,
                        channelsPerGroup);
  }
  if (i >= totalVecs)
    return;

  const Vec v = reinterpret_cast<const Vec *>(x)[i];
  A r[V];
  loadResidual<T, V>(ep.residual, int64_t(i) * V, r);
  Vec o;
#pragma unroll
  for (int e = 0; e < V; ++e)
    o.v[e] = GnIo<T>::store(
        applyAffine<Tr>(GnIo<T>::load(v.v[e], io) - k.mean, k.a, k.b, r[e],
                        ep.activation, ep.alpha),
        io);
  reinterpret_cast<Vec *>(y)[i] = o;
}

// HIP rejects launches whose gridDim.x * blockDim.x exceeds 32 bits, so a
// tensor with more vectors than that runs on a capped grid where each block
// strides over block-sized spans with 64-bit indices.
template <typename T, typename P, int V, typename IndexT, bool GridStride>
__global__ void __launch_bounds__(kBlock)
    gn_apply_nchw(const T *__restrict__ x, const P *__restrict__ scale,
                  const P *__restrict__ bias, T *__restrict__ y,
                  const typename GroupNormTraits<T>::Compute *__restrict__ stats,
                  IndexT rowVecs, IndexT totalVecs, IndexT channels,
                  IndexT groups, IndexT channelsPerGroup, Epilogue<T> ep,
                  GnIoParams<T> io) {
  if constexpr (GridStride) {
    const IndexT step = IndexT(gridDim.x) * blockDim.x;
    for (IndexT first = IndexT(blockIdx.x) * blockDim.x; first < totalVecs;
         first += step)
      gnApplyNchwBlock<T, P, V>(first, x, scale, bias, y, stats, rowVecs,
                                totalVecs, channels, groups, channelsPerGroup,
                                ep, io);
  } else {
    gnApplyNchwBlock<T, P, V>(IndexT(blockIdx.x) * blockDim.x, x, scale, bias,
                              y, stats, rowVecs, totalVecs, channels, groups,
                              channelsPerGroup, ep, io);
  }
}

// Sum over a block of TPB threads. Lanes combine with an xor butterfly, then
// every thread adds the per-wave sums in the same order, so all threads get
// the same deterministic result. `sh` holds TPB / warpSize values and must
// not be reused by a later call without a barrier.
template <typename A, int TPB>
__device__ inline A rowBlockSum(A v, A *sh) {
  for (int o = warpSize / 2; o > 0; o >>= 1)
    v += __shfl_xor(v, o);
  if (threadIdx.x % warpSize == 0)
    sh[threadIdx.x / warpSize] = v;
  __syncthreads();
  A r = A(0);
  const int waves = TPB / warpSize;
  for (int w = 0; w < waves; ++w)
    r += sh[w];
  return r;
}

// Channels-first, one block per (n, group), with the group held in registers:
// thread t owns vectors t, t + TPB, ..., t + (C - 1) * TPB. The group is read
// once; the mean and the sum of squared deviations are exact two-pass sums
// over the registers, relative to the group's first value so the mean's
// rounding stays at the scale of the spread.
// groupSize <= TPB * C * V and spatial % V == 0, so a vector never crosses a
// channel and all intra-group offsets fit in 32 bits.
template <typename T, int V, int TPB, int C>
__device__ __forceinline__ void
gn_row_device(const T *__restrict__ x, const T *__restrict__ scale,
              const T *__restrict__ bias, T *__restrict__ y, int groupSize,
              int spatial, int64_t groups, int channelsPerGroup, float epsilon,
              Epilogue<T> ep) {
  using Tr = GroupNormTraits<T>;
  using A = typename Tr::Compute;
  // warpSize is at least 32.
  __shared__ A sSum[TPB / 32];
  __shared__ A sSq[TPB / 32];

  const int64_t ng = blockIdx.x;
  const int64_t base = ng * groupSize;
  const int vectors = groupSize / V;
  const A shift = Tr::load(x[base]);

  A v[C][V];
  A s = A(0);
#pragma unroll
  for (int j = 0; j < C; ++j) {
    const int idx = threadIdx.x + j * TPB;
    if (idx < vectors) {
      GnVec<T, V> in =
          *reinterpret_cast<const GnVec<T, V> *>(x + base + idx * V);
#pragma unroll
      for (int k = 0; k < V; ++k) {
        v[j][k] = Tr::load(in.v[k]);
        s += v[j][k] - shift;
      }
    }
  }
  const A mean = shift + rowBlockSum<A, TPB>(s, sSum) / A(groupSize);

  A q = A(0);
#pragma unroll
  for (int j = 0; j < C; ++j) {
    if (threadIdx.x + j * TPB < vectors) {
#pragma unroll
      for (int k = 0; k < V; ++k) {
        const A d = v[j][k] - mean;
        q += d * d;
      }
    }
  }
  const A var = rowBlockSum<A, TPB>(q, sSq) / A(groupSize);
  const A invStd = A(1) / sqrt(var + A(epsilon));

  const int64_t c0 = (ng % groups) * channelsPerGroup;
#pragma unroll
  for (int j = 0; j < C; ++j) {
    const int idx = threadIdx.x + j * TPB;
    if (idx < vectors) {
      const int64_t c = c0 + (idx * V) / spatial;
      const A a = Tr::load(scale[c]) * invStd;
      const A b = Tr::load(bias[c]);
      const int64_t offset = base + idx * V;
      A r[V];
      loadResidual<T, V>(ep.residual, offset, r);
      GnVec<T, V> o;
#pragma unroll
      for (int k = 0; k < V; ++k)
        o.v[k] = Tr::store(applyAffine<Tr>(v[j][k] - mean, a, b, r[k],
                                           ep.activation, ep.alpha));
      *reinterpret_cast<GnVec<T, V> *>(y + offset) = o;
    }
  }
}

#if !defined(HIP_EP_DEVICE_ONLY)
template <typename T, int V, int TPB, int C>
__global__ void __launch_bounds__(TPB)
    gn_row(const T *__restrict__ x, const T *__restrict__ scale,
           const T *__restrict__ bias, T *__restrict__ y, int groupSize,
           int spatial, int64_t groups, int channelsPerGroup, float epsilon,
           Epilogue<T> ep) {
  gn_row_device<T, V, TPB, C>(x, scale, bias, y, groupSize, spatial, groups,
                              channelsPerGroup, epsilon, ep);
}
#endif // !defined(HIP_EP_DEVICE_ONLY)

template <typename A> __device__ inline A blockSum(A *sBuf, A v) {
  sBuf[threadIdx.x] = v;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
      sBuf[threadIdx.x] += sBuf[threadIdx.x + stride];
    __syncthreads();
  }
  A r = sBuf[0];
  __syncthreads();
  return r;
}

// Fused path: one block per (n, group), exact two-pass variance, then apply.
// Channels-last elements are visited pixel-major so that a group's channels
// at one pixel are read together.
template <typename T, typename P>
__device__ __forceinline__ void
gn_fused_device(const T *__restrict__ x, const P *__restrict__ scale,
                const P *__restrict__ bias, T *__restrict__ y,
                int64_t channels, int64_t spatial, int64_t groups,
                int channelsLast, float epsilon, Epilogue<T> ep,
                GnIoParams<T> io) {
  using Tr = GroupNormTraits<T>;
  using A = typename Tr::Compute;
  __shared__ A sBuf[kBlock];

  const int64_t ng = blockIdx.x;
  const int64_t n = ng / groups;
  const int64_t g = ng - n * groups;
  const int64_t cpg = channels / groups;
  const int64_t count = cpg * spatial;
  const int64_t c0 = g * cpg;

  auto offsetOf = [&](int64_t i, int64_t &c) {
    if (channelsLast) {
      int64_t px = i / cpg;
      int64_t lc = i - px * cpg;
      c = c0 + lc;
      return (n * spatial + px) * channels + c;
    }
    int64_t lc = i / spatial;
    c = c0 + lc;
    return ng * count + i;
  };

  // Summing relative to the group's first value keeps the rounding of the
  // mean at the scale of the spread rather than of |mean|.
  int64_t firstC;
  const A shift = GnIo<T>::load(x[offsetOf(0, firstC)], io);
  A local = A(0);
  for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
    int64_t c;
    local += GnIo<T>::load(x[offsetOf(i, c)], io) - shift;
  }
  const A mean = shift + blockSum(sBuf, local) / A(count);

  local = A(0);
  for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
    int64_t c;
    A d = GnIo<T>::load(x[offsetOf(i, c)], io) - mean;
    local += d * d;
  }
  const A var = blockSum(sBuf, local) / A(count);
  const A invStd = A(1) / sqrt(var + A(epsilon));

  for (int64_t i = threadIdx.x; i < count; i += blockDim.x) {
    int64_t c;
    int64_t off = offsetOf(i, c);
    A a = GroupNormTraits<P>::load(scale[c]) * invStd;
    A r = loadResidualAt<T>(ep.residual, off);
    y[off] = GnIo<T>::store(
        applyAffine<Tr>(GnIo<T>::load(x[off], io) - mean, a,
                        GroupNormTraits<P>::load(bias[c]), r, ep.activation,
                        ep.alpha),
        io);
  }
}

#if defined(HIP_EP_DEVICE_ONLY)
} // namespace

#define HIPEP_NATIVE_GN_ROW_ENTRY(dsuf, T, TPB, C)                             \
  extern "C" __global__ __launch_bounds__(TPB) void                            \
  hipep_native_group_norm_row_##dsuf##_b##TPB##_c##C(                          \
      const T *__restrict__ x, const T *__restrict__ scale,                    \
      const T *__restrict__ bias, T *__restrict__ y, int groupSize,            \
      int spatial, int64_t groups, int channelsPerGroup, float epsilon,        \
      int activation, float alpha) {                                           \
    gn_row_device<T, 16 / sizeof(T), TPB, C>(                                  \
        x, scale, bias, y, groupSize, spatial, groups, channelsPerGroup,       \
        epsilon, Epilogue<T>{nullptr, activation, alpha});                     \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(TPB) void                            \
  hipep_native_group_norm_row_res_##dsuf##_b##TPB##_c##C(                      \
      const T *__restrict__ x, const T *__restrict__ scale,                    \
      const T *__restrict__ bias, const T *__restrict__ residual,              \
      T *__restrict__ y, int groupSize, int spatial, int64_t groups,           \
      int channelsPerGroup, float epsilon, int activation, float alpha) {      \
    gn_row_device<T, 16 / sizeof(T), TPB, C>(                                  \
        x, scale, bias, y, groupSize, spatial, groups, channelsPerGroup,       \
        epsilon, Epilogue<T>{residual, activation, alpha});                    \
  }

#define HIPEP_NATIVE_GN_DTYPE(dsuf, T)                                         \
  HIPEP_NATIVE_GN_ROW_ENTRY(dsuf, T, 64, 1)                                    \
  HIPEP_NATIVE_GN_ROW_ENTRY(dsuf, T, 128, 1)                                   \
  HIPEP_NATIVE_GN_ROW_ENTRY(dsuf, T, 256, 1)                                   \
  HIPEP_NATIVE_GN_ROW_ENTRY(dsuf, T, 512, 1)                                   \
  HIPEP_NATIVE_GN_ROW_ENTRY(dsuf, T, 512, 2)                                   \
  HIPEP_NATIVE_GN_ROW_ENTRY(dsuf, T, 512, 4)                                   \
  HIPEP_NATIVE_GN_ROW_ENTRY(dsuf, T, 512, 8)                                   \
  extern "C" __global__ __launch_bounds__(kBlock) void                         \
  hipep_native_group_norm_fused_##dsuf(                                        \
      const T *__restrict__ x, const T *__restrict__ scale,                    \
      const T *__restrict__ bias, T *__restrict__ y, int64_t channels,         \
      int64_t spatial, int64_t groups, int channelsLast, float epsilon,        \
      int activation, float alpha) {                                           \
    gn_fused_device<T, T>(x, scale, bias, y, channels, spatial, groups,        \
                          channelsLast, epsilon,                               \
                          Epilogue<T>{nullptr, activation, alpha}, {});        \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(kBlock) void                         \
  hipep_native_group_norm_fused_res_##dsuf(                                    \
      const T *__restrict__ x, const T *__restrict__ scale,                    \
      const T *__restrict__ bias, const T *__restrict__ residual,              \
      T *__restrict__ y, int64_t channels, int64_t spatial, int64_t groups,    \
      int channelsLast, float epsilon, int activation, float alpha) {          \
    gn_fused_device<T, T>(x, scale, bias, y, channels, spatial, groups,        \
                          channelsLast, epsilon,                               \
                          Epilogue<T>{residual, activation, alpha}, {});       \
  }

HIPEP_NATIVE_GN_DTYPE(f16, __half)
HIPEP_NATIVE_GN_DTYPE(bf16, __hip_bfloat16)
HIPEP_NATIVE_GN_DTYPE(f32, float)

#undef HIPEP_NATIVE_GN_DTYPE
#undef HIPEP_NATIVE_GN_ROW_ENTRY

#else // !defined(HIP_EP_DEVICE_ONLY)

template <typename T, typename P>
__global__ void __launch_bounds__(kBlock)
    gn_fused(const T *__restrict__ x, const P *__restrict__ scale,
             const P *__restrict__ bias, T *__restrict__ y, int64_t channels,
             int64_t spatial, int64_t groups, int channelsLast, float epsilon,
             Epilogue<T> ep, GnIoParams<T> io) {
  gn_fused_device<T, P>(x, scale, bias, y, channels, spatial, groups,
                        channelsLast, epsilon, ep, io);
}

// Unit count and resident threads per unit of the current device.
hipError_t deviceUnits(int &units, int &threadsPerUnit) {
  int dev = 0;
  hipError_t err = hipGetDevice(&dev);
  if (err != hipSuccess)
    return err;
  err = hipDeviceGetAttribute(&units, hipDeviceAttributeMultiprocessorCount,
                              dev);
  if (err != hipSuccess)
    return err;
  err = hipDeviceGetAttribute(&threadsPerUnit,
                              hipDeviceAttributeMaxThreadsPerMultiProcessor,
                              dev);
  if (err != hipSuccess)
    return err;
  if (units <= 0 || threadsPerUnit < kRowThreads)
    return hipErrorInvalidDevice;
  return hipSuccess;
}

// The number of split blocks that keeps the current device busy.
hipError_t splitTargetBlocks(int64_t &blocks) {
  int units = 0, threadsPerUnit = 0;
  if (hipError_t err = deviceUnits(units, threadsPerUnit); err != hipSuccess)
    return err;
  blocks = int64_t(units) * (threadsPerUnit / kBlock) * kResidentRounds;
  return hipSuccess;
}

// Read once: the env lookup would otherwise run on every launch.
int64_t minSplitCount() {
  static const int64_t value = [] {
    char buf[32] = {};
#ifdef _WIN32
    unsigned long len = GetEnvironmentVariableA(
        "HIPDNN_EP_GROUPNORM_SPLIT_SIZE", buf, sizeof(buf));
    if (len == 0 || len >= sizeof(buf))
      return kMinSplitCount;
#else
    const char *v = getenv("HIPDNN_EP_GROUPNORM_SPLIT_SIZE");
    if (!v)
      return kMinSplitCount;
    snprintf(buf, sizeof(buf), "%s", v);
#endif
    char *end = nullptr;
    long long parsed = strtoll(buf, &end, 10);
    return end != buf && *end == '\0' && parsed > 0 ? int64_t(parsed)
                                                    : kMinSplitCount;
  }();
  return value;
}

// Most blocks the channels-first flat apply launches; larger tensors use the
// grid-stride kernel. The default is HIP's launch limit. A smaller value set
// through the environment sends ordinary shapes down the grid-stride path so
// that it can be tested without multi-gigabyte tensors.
int64_t applyMaxBlocks() {
  static const int64_t value = [] {
    constexpr int64_t kLimit = int64_t(UINT32_MAX) / kBlock;
    char buf[32] = {};
#ifdef _WIN32
    unsigned long len = GetEnvironmentVariableA(
        "HIPDNN_EP_GROUPNORM_APPLY_MAX_BLOCKS", buf, sizeof(buf));
    if (len == 0 || len >= sizeof(buf))
      return kLimit;
#else
    const char *v = getenv("HIPDNN_EP_GROUPNORM_APPLY_MAX_BLOCKS");
    if (!v)
      return kLimit;
    snprintf(buf, sizeof(buf), "%s", v);
#endif
    char *end = nullptr;
    long long parsed = strtoll(buf, &end, 10);
    return end != buf && *end == '\0' && parsed > 0
               ? std::min<int64_t>(parsed, kLimit)
               : kLimit;
  }();
  return value;
}

int64_t ceilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

size_t alignUp(size_t v) {
  return (v + kWorkspaceAlign - 1) / kWorkspaceAlign * kWorkspaceAlign;
}

// The widest vector the kernels of a type exist for, in elements: a 16-byte
// vector, except for 16-bit codes, which have the scalar kernels only
// (launchGroupNorm).
int maxVecOf(int hipDtype, int elemSize) {
  if (hipDtype == HIP_DTYPE_INT16 || hipDtype == HIP_DTYPE_UINT16)
    return 1;
  return 16 / elemSize;
}

bool isQuantizedDtype(int hipDtype) {
  return hipDtype == HIP_DTYPE_INT8 || hipDtype == HIP_DTYPE_UINT8 ||
         hipDtype == HIP_DTYPE_INT16 || hipDtype == HIP_DTYPE_UINT16;
}

int elemSizeOf(int hipDtype) {
  switch (hipDtype) {
  case HIP_DTYPE_FLOAT16:
  case HIP_DTYPE_BFLOAT16:
    return 2;
  case HIP_DTYPE_FLOAT32:
    return 4;
  case HIP_DTYPE_FLOAT64:
    return 8;
  case HIP_DTYPE_INT8:
  case HIP_DTYPE_UINT8:
    return 1;
  case HIP_DTYPE_INT16:
  case HIP_DTYPE_UINT16:
    return 2;
  default:
    return 0;
  }
}

int accSizeOf(int hipDtype) { return hipDtype == HIP_DTYPE_FLOAT64 ? 8 : 4; }

struct Plan {
  bool split = false;
  // gn_row: rowThreads threads per block, rowChunks vectors per thread.
  bool row = false;
  int rowThreads = 0;
  int rowChunks = 0;
  int vec = 1;
  int partials = 1; // pixel blocks (channels_last) or chunks per group
  // channels_last tiling
  NhwcTile tile{};
  // channels_first tiling
  int64_t statsChunk = 0;
  int64_t applyBlocks = 0;
  bool apply32 = false; // the flat apply indexes in 32 bits

  int slotsPerGroup() const {
    return partials * (tile.subBlocks > 0 ? tile.subBlocks : 1);
  }
};

size_t workspaceBytesFor(const Plan &plan, int64_t ng, int accSize) {
  if (!plan.split)
    return 0;
  size_t slots = static_cast<size_t>(ng) * plan.slotsPerGroup();
  return 2 * alignUp(slots * accSize) + alignUp(slots * sizeof(int64_t)) +
         alignUp(static_cast<size_t>(ng) * 2 * accSize);
}

// Lays out the split partitions for `partials` blocks per group (an upper
// bound; the returned plan may use fewer).
void layoutPartials(Plan &plan, int64_t partials, int64_t spatial,
                    int64_t groupSize, int channelsLast) {
  if (channelsLast) {
    plan.tile.pixelsPerBlock = ceilDiv(spatial, partials);
    plan.partials =
        static_cast<int>(ceilDiv(spatial, plan.tile.pixelsPerBlock));
  } else {
    int64_t chunk = ceilDiv(groupSize, partials);
    chunk = ceilDiv(chunk, plan.vec) * plan.vec;
    plan.statsChunk = chunk;
    plan.partials = static_cast<int>(ceilDiv(groupSize, chunk));
  }
}

// `aligned(v)` tells whether all tensors allow v-wide vector access. Fails
// only when the device cannot be queried.
template <typename AlignFn>
hipError_t makePlan(int64_t n, int64_t c, int64_t spatial, int64_t groups,
                    int channelsLast, int elemSize, int maxVec,
                    bool rowKernels, AlignFn aligned, Plan &plan) {
  plan = Plan{};
  const int64_t cpg = c / groups;
  const int64_t groupSize = cpg * spatial;
  int vec = maxVec;
  const int64_t divisor = channelsLast ? cpg : spatial;
  while (vec > 1 && (divisor % vec != 0 || !aligned(vec)))
    vec /= 2;
  plan.vec = vec;

  // A group that fits in one block's registers is read once instead of twice.
  // Above the split size it still has to fill the device: at least half of
  // the resident threads.
  const int64_t vectors = groupSize / vec;
  if (rowKernels && !channelsLast && vec == 16 / elemSize &&
      vectors <= int64_t(kRowThreads) * kRowMaxChunks) {
    int threads = kRowMinThreads;
    while (threads < kRowThreads && threads < vectors)
      threads *= 2;
    int chunks = 1;
    while (int64_t(threads) * chunks < vectors)
      chunks *= 2;
    bool useRow = groupSize < minSplitCount();
    if (!useRow) {
      int units = 0, threadsPerUnit = 0;
      if (hipError_t err = deviceUnits(units, threadsPerUnit);
          err != hipSuccess)
        return err;
      useRow = n * groups * threads >= int64_t(units) * threadsPerUnit / 2;
    }
    if (useRow) {
      plan.row = true;
      plan.rowThreads = threads;
      plan.rowChunks = chunks;
      return hipSuccess;
    }
  }

  if (groupSize < minSplitCount() || cpg > INT32_MAX)
    return hipSuccess;

  int64_t targetBlocks = 0;
  if (hipError_t err = splitTargetBlocks(targetBlocks); err != hipSuccess)
    return err;
  int64_t partials;
  int64_t maxPartials = kMaxPartials;
  if (channelsLast) {
    const int64_t threadsPerGroup = cpg / vec;
    NhwcTile &t = plan.tile;
    t.channelsPerGroup = static_cast<int>(cpg);
    if (threadsPerGroup > kBlock) {
      t.subBlocks = static_cast<int>(ceilDiv(threadsPerGroup, kBlock));
      t.tx = static_cast<int>(ceilDiv(threadsPerGroup, t.subBlocks));
      t.groupsPerBlock = 1;
      t.channelBlocks = static_cast<int>(groups * t.subBlocks);
      maxPartials = std::max<int64_t>(1, kMaxPartials / t.subBlocks);
    } else {
      t.subBlocks = 1;
      t.groupsPerBlock = static_cast<int>(std::min<int64_t>(
          groups, std::max<int64_t>(1, kBlock / threadsPerGroup)));
      t.tx = static_cast<int>(t.groupsPerBlock * threadsPerGroup);
      t.channelBlocks = static_cast<int>(ceilDiv(groups, t.groupsPerBlock));
    }
    const int64_t ty = std::max(1, kBlock / t.tx);
    const int64_t base = n * t.channelBlocks;
    partials = ceilDiv(targetBlocks, base);
    partials = std::min(partials, ceilDiv(spatial, ty * kMinVectorsPerThread));
  } else {
    const int64_t base = n * groups;
    partials = ceilDiv(targetBlocks, base);
    partials = std::min(
        partials, ceilDiv(groupSize, int64_t(kBlock) * vec * kMinVectorsPerThread));
    const int64_t totalVecs = n * c * (spatial / vec);
    plan.applyBlocks = ceilDiv(totalVecs, kBlock);
    plan.apply32 = plan.applyBlocks * kBlock <= int64_t(UINT32_MAX);
  }
  partials = std::max<int64_t>(1, std::min(partials, maxPartials));
  layoutPartials(plan, partials, spatial, groupSize, channelsLast);
  plan.split = true;
  return hipSuccess;
}

// Shrinks the split so that its partials fit in `bytes`, or falls back to the
// fused kernel.
void fitWorkspace(Plan &plan, int64_t ng, int accSize, size_t bytes,
                  int64_t spatial, int64_t groupSize, int channelsLast) {
  if (!plan.split || workspaceBytesFor(plan, ng, accSize) <= bytes)
    return;
  size_t fixed = alignUp(static_cast<size_t>(ng) * 2 * accSize) +
                 3 * kWorkspaceAlign;
  size_t perPartial = static_cast<size_t>(ng) *
                      (2 * accSize + sizeof(int64_t)) *
                      (plan.slotsPerGroup() / plan.partials);
  int64_t cap =
      bytes > fixed ? static_cast<int64_t>((bytes - fixed) / perPartial) : 0;
  if (cap < 1) {
    plan.split = false;
    return;
  }
  layoutPartials(plan, std::min<int64_t>(cap, plan.partials), spatial,
                 groupSize, channelsLast);
  if (workspaceBytesFor(plan, ng, accSize) > bytes)
    plan.split = false;
}

template <typename A>
Partials<A> carvePartials(void *workspace, int64_t ng, int partials) {
  size_t slots = static_cast<size_t>(ng) * partials;
  char *p = static_cast<char *>(workspace);
  Partials<A> out;
  out.mean = reinterpret_cast<A *>(p);
  p += alignUp(slots * sizeof(A));
  out.m2 = reinterpret_cast<A *>(p);
  p += alignUp(slots * sizeof(A));
  out.count = reinterpret_cast<int64_t *>(p);
  p += alignUp(slots * sizeof(int64_t));
  out.stats = reinterpret_cast<A *>(p);
  return out;
}

template <typename T, typename P, int V>
void launchSplit(hipStream_t stream, const T *x, const P *scale, const P *bias,
                 T *y, int64_t n, int64_t c, int64_t spatial, int64_t groups,
                 int channelsLast, Epilogue<T> ep, float epsilon,
                 const Plan &plan, void *workspace, GnIoParams<T> io) {
  using A = typename GroupNormTraits<T>::Compute;
  const int64_t ng = n * groups;
  const int cpg = static_cast<int>(c / groups);
  const int slots = plan.slotsPerGroup();
  Partials<A> parts = carvePartials<A>(workspace, ng, slots);
  const dim3 block(kBlock);
  if (channelsLast) {
    const NhwcTile &t = plan.tile;
    const int ty = std::max(1, kBlock / t.tx);
    const dim3 tile(t.tx * ty);
    const dim3 grid(static_cast<unsigned>(n * t.channelBlocks),
                    static_cast<unsigned>(plan.partials));
    hipLaunchKernelGGL(HIP_KERNEL_NAME(gn_stats_nhwc<T, V>), grid, tile, 0,
                       stream, x, parts, c, spatial, groups, t, io);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(gn_finalize<A>),
                       dim3(static_cast<unsigned>(ng)), block, 0, stream,
                       parts, slots, epsilon);
    // One vector per thread wins once a thread would otherwise walk more than
    // a few dozen pixels. Shorter walks keep the tiled kernel: a flat grid
    // there spends more on launch and on reloading scale and bias.
    constexpr int kFlatMinIters = 32;
    if (t.pixelsPerBlock <= int64_t(ty) * kFlatMinIters) {
      hipLaunchKernelGGL(HIP_KERNEL_NAME(gn_apply_nhwc_tiled<T, P, V>), grid,
                         tile, 0, stream, x, scale, bias, y, parts.stats, c,
                         spatial, groups, t, ep, io);
    } else {
      const auto gridCap = []() {
        int dev = 0, maxGridY = 0;
        if (hipGetDevice(&dev) != hipSuccess ||
            hipDeviceGetAttribute(&maxGridY, hipDeviceAttributeMaxGridDimY,
                                  dev) != hipSuccess ||
            maxGridY <= 0)
          return int64_t(65535);
        return int64_t(maxGridY);
      }();
      const int64_t applyRows = ceilDiv(spatial, ty);
      const int64_t applyX = n * t.channelBlocks;
      if (applyRows <= gridCap && applyX <= int64_t(UINT32_MAX)) {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gn_apply_nhwc<T, P, V, false>),
                           dim3(static_cast<unsigned>(applyX),
                                static_cast<unsigned>(applyRows)),
                           tile, 0, stream, x, scale, bias, y, parts.stats, c,
                           spatial, groups, t, applyRows, ep, io);
      } else {
        const int64_t rows = std::min(applyRows, gridCap);
        hipLaunchKernelGGL(HIP_KERNEL_NAME(gn_apply_nhwc<T, P, V, true>),
                           dim3(static_cast<unsigned>(applyX),
                                static_cast<unsigned>(rows)),
                           tile, 0, stream, x, scale, bias, y, parts.stats, c,
                           spatial, groups, t, applyRows, ep, io);
      }
    }
  } else {
    const dim3 statsGrid(static_cast<unsigned>(ng),
                         static_cast<unsigned>(plan.partials));
    hipLaunchKernelGGL(HIP_KERNEL_NAME(gn_stats_nchw<T, V>), statsGrid, block,
                       0, stream, x, parts, int64_t(cpg) * spatial,
                       plan.statsChunk, io);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(gn_finalize<A>),
                       dim3(static_cast<unsigned>(ng)), block, 0, stream,
                       parts, slots, epsilon);
    const int64_t rowVecs = spatial / V;
    const int64_t totalVecs = n * c * rowVecs;
    const int64_t maxBlocks = applyMaxBlocks();
    if (plan.apply32 && plan.applyBlocks <= maxBlocks)
      hipLaunchKernelGGL(
          HIP_KERNEL_NAME(gn_apply_nchw<T, P, V, uint32_t, false>),
          dim3(static_cast<unsigned>(plan.applyBlocks)), block, 0, stream, x,
          scale, bias, y, parts.stats, uint32_t(rowVecs), uint32_t(totalVecs),
          uint32_t(c), uint32_t(groups), uint32_t(cpg), ep, io);
    else
      hipLaunchKernelGGL(
          HIP_KERNEL_NAME(gn_apply_nchw<T, P, V, uint64_t, true>),
          dim3(static_cast<unsigned>(std::min(plan.applyBlocks, maxBlocks))),
          block, 0, stream, x, scale, bias, y, parts.stats, uint64_t(rowVecs),
          uint64_t(totalVecs), uint64_t(c), uint64_t(groups), uint64_t(cpg), ep,
          io);
  }
}

template <typename T, int V, int TPB, int C>
void launchRowKernel(hipStream_t stream, const T *x, const T *scale,
                     const T *bias, T *y, int64_t n, int64_t c,
                     int64_t spatial, int64_t groups, Epilogue<T> ep,
                     float epsilon) {
  const int cpg = static_cast<int>(c / groups);
  hipLaunchKernelGGL(HIP_KERNEL_NAME(gn_row<T, V, TPB, C>),
                     dim3(static_cast<unsigned>(n * groups)), dim3(TPB), 0,
                     stream, x, scale, bias, y, static_cast<int>(cpg * spatial),
                     static_cast<int>(spatial), groups, cpg, epsilon, ep);
}

// gn_row always uses the widest vector (16 bytes).
template <typename T>
void launchRow(hipStream_t stream, const T *x, const T *scale, const T *bias,
               T *y, int64_t n, int64_t c, int64_t spatial, int64_t groups,
               Epilogue<T> ep, float epsilon, const Plan &plan) {
  constexpr int V = 16 / sizeof(T);
#define GN_ROW_CASE(TPB, C)                                                    \
  if (plan.rowThreads == TPB && plan.rowChunks == C) {                         \
    launchRowKernel<T, V, TPB, C>(stream, x, scale, bias, y, n, c, spatial,    \
                                  groups, ep, epsilon);                        \
    return;                                                                    \
  }
  GN_ROW_CASE(64, 1)
  GN_ROW_CASE(128, 1)
  GN_ROW_CASE(256, 1)
  GN_ROW_CASE(512, 1)
  GN_ROW_CASE(512, 2)
  GN_ROW_CASE(512, 4)
  GN_ROW_CASE(512, 8)
#undef GN_ROW_CASE
}

template <typename T, typename P = T>
void launchGroupNorm(hipStream_t stream, const void *input, const void *scale,
                     const void *bias, const void *residual, void *output,
                     int64_t n, int64_t c, int64_t spatial, int64_t groups,
                     int channelsLast, int activation, float alpha,
                     float epsilon, const Plan &plan, void *workspace,
                     GnIoParams<T> io = {}) {
  const T *x = static_cast<const T *>(input);
  const P *s = static_cast<const P *>(scale);
  const P *b = static_cast<const P *>(bias);
  T *y = static_cast<T *>(output);
  const Epilogue<T> ep{static_cast<const T *>(residual), activation, alpha};
  // The register kernels exist for the float types only (makePlan does not
  // plan them for codes).
  if constexpr (!std::is_integral_v<T>) {
    if (plan.row) {
      launchRow<T>(stream, x, s, b, y, n, c, spatial, groups, ep, epsilon,
                   plan);
      return;
    }
  }
  if (!plan.split) {
    hipLaunchKernelGGL(HIP_KERNEL_NAME(gn_fused<T, P>),
                       dim3(static_cast<unsigned>(n * groups)), dim3(kBlock),
                       0, stream, x, s, b, y, c, spatial, groups, channelsLast,
                       epsilon, ep, io);
    return;
  }
  // The vector widths exist once per element type; 16-bit codes take the
  // scalar kernels at every width instead of a set of their own.
  constexpr int kMaxVec =
      std::is_integral_v<T> && sizeof(T) == 2 ? 1 : 16 / sizeof(T);
  switch (plan.vec) {
  case 16:
    if constexpr (kMaxVec >= 16) {
      launchSplit<T, P, 16>(stream, x, s, b, y, n, c, spatial, groups,
                            channelsLast, ep, epsilon, plan, workspace, io);
      return;
    }
    break;
  case 8:
    if constexpr (kMaxVec >= 8) {
      launchSplit<T, P, 8>(stream, x, s, b, y, n, c, spatial, groups,
                           channelsLast, ep, epsilon, plan, workspace, io);
      return;
    }
    break;
  case 4:
    if constexpr (kMaxVec >= 4) {
      launchSplit<T, P, 4>(stream, x, s, b, y, n, c, spatial, groups,
                           channelsLast, ep, epsilon, plan, workspace, io);
      return;
    }
    break;
  case 2:
    if constexpr (kMaxVec >= 2) {
      launchSplit<T, P, 2>(stream, x, s, b, y, n, c, spatial, groups,
                           channelsLast, ep, epsilon, plan, workspace, io);
      return;
    }
    break;
  default:
    break;
  }
  launchSplit<T, P, 1>(stream, x, s, b, y, n, c, spatial, groups, channelsLast,
                       ep, epsilon, plan, workspace, io);
}

bool validArgs(int64_t n, int64_t c, int64_t spatial, int64_t groups,
               int channelsLast, int activation) {
  if (groups <= 0 || c % groups != 0 ||
      (channelsLast != 0 && channelsLast != 1) ||
      activation < HIP_GROUP_NORM_ACT_NONE ||
      activation > HIP_GROUP_NORM_ACT_LEAKY_RELU)
    return false;
  return n <= static_cast<int64_t>(UINT32_MAX) / groups &&
         n <= static_cast<int64_t>(UINT32_MAX) / c;
}

} // namespace

extern "C" size_t hip_group_norm_workspace_bytes(int64_t n, int64_t c,
                                                 int64_t spatial,
                                                 int64_t groups,
                                                 int channels_last,
                                                 int hip_dtype) {
  if (n <= 0 || c <= 0 || spatial <= 0 ||
      !validArgs(n, c, spatial, groups, channels_last, 0))
    return 0;
  int elemSize = elemSizeOf(hip_dtype);
  if (elemSize == 0)
    return 0;
  // A failed device query leaves the plan unsplit; hip_group_norm then
  // reports the same failure.
  Plan plan;
  if (makePlan(n, c, spatial, groups, channels_last, elemSize,
               maxVecOf(hip_dtype, elemSize), !isQuantizedDtype(hip_dtype),
               [](int) { return true; }, plan) != hipSuccess)
    return 0;
  return workspaceBytesFor(plan, n * groups, accSizeOf(hip_dtype));
}

extern "C" int hip_group_norm(void *stream, const void *input,
                              const void *scale, const void *bias, void *output,
                              int64_t n, int64_t c, int64_t spatial,
                              int64_t groups, int channels_last, int activation,
                              float epsilon, void *workspace,
                              size_t workspace_bytes, int hip_dtype) {
  return hip_group_norm_ex(stream, input, scale, bias, nullptr, output, n, c,
                           spatial, groups, channels_last, activation, 0.0f,
                           epsilon, workspace, workspace_bytes, hip_dtype);
}

namespace {

// `io` is null for a float tensor; with it, hip_dtype is the storage type of
// the codes, scale and bias are fp32 and there is no residual.
int groupNorm(void *stream, const void *input, const void *scale,
              const void *bias, const void *residual, void *output, int64_t n,
              int64_t c, int64_t spatial, int64_t groups, int channels_last,
              int activation, float alpha, float epsilon, void *workspace,
              size_t workspace_bytes, int hip_dtype, const hip_qdq_io_t *io) {
  if (n <= 0 || c <= 0 || spatial <= 0)
    return 0;
  if (!validArgs(n, c, spatial, groups, channels_last, activation))
    return -1;
  const int elemSize = elemSizeOf(hip_dtype);
  if (elemSize == 0) {
    fprintf(stderr, "[custom_kernels] hip_group_norm: unsupported dtype=%d\n",
            hip_dtype);
    return -1;
  }

  // The NHWC apply kernels also load scale and bias vec elements at a time, so
  // they need the same alignment as X, Y and the residual (a null pointer
  // counts as aligned).
  const int paramSize = io ? static_cast<int>(sizeof(float)) : elemSize;
  auto aligned = [&](int vec) {
    uintptr_t mask = static_cast<uintptr_t>(vec) * elemSize - 1;
    uintptr_t paramMask = static_cast<uintptr_t>(vec) * paramSize - 1;
    return ((reinterpret_cast<uintptr_t>(input) |
             reinterpret_cast<uintptr_t>(output) |
             reinterpret_cast<uintptr_t>(residual)) &
            mask) == 0 &&
           ((reinterpret_cast<uintptr_t>(scale) |
             reinterpret_cast<uintptr_t>(bias)) &
            paramMask) == 0;
  };
  Plan plan;
  if (hipError_t err = makePlan(n, c, spatial, groups, channels_last,
                                elemSize, maxVecOf(hip_dtype, elemSize),
                                io == nullptr, aligned, plan);
      err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_group_norm: device query failed: %s\n",
            hipGetErrorString(err));
    return static_cast<int>(err);
  }
  if (!workspace)
    workspace_bytes = 0;
  fitWorkspace(plan, n * groups, accSizeOf(hip_dtype), workspace_bytes,
               spatial, (c / groups) * spatial, channels_last);

  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_group_norm: dtype=%d n=%lld c=%lld spatial=%lld "
      "groups=%lld channels_last=%d activation=%d alpha=%f residual=%d "
      "eps=%f path=%s vec=%d partials=%d row=%dx%d\n",
      hip_dtype, (long long)n, (long long)c, (long long)spatial,
      (long long)groups, channels_last, activation, alpha,
      residual ? 1 : 0, epsilon,
      plan.row ? "row" : (plan.split ? "split" : "fused"), plan.vec,
      plan.partials, plan.rowThreads, plan.rowChunks);

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  // A residual and a LeakyRelu stand for separate ops over stored tensors
  // (see RoundedEpilogue). SiLU belongs to the norm op and is not rounded.
  // For float and double the rounding is the identity.
  const bool rounded = activation == HIP_GROUP_NORM_ACT_LEAKY_RELU ||
                       (residual && activation != HIP_GROUP_NORM_ACT_SILU);
  if (io) {
    int rc = hip_qdq_dispatch(hip_dtype, [&](auto tag) {
      using T = typename decltype(tag)::type;
      launchGroupNorm<T, float>(hip_stream, input, scale, bias, nullptr,
                                output, n, c, spatial, groups, channels_last,
                                activation, alpha, epsilon, plan, workspace,
                                *io);
      return 0;
    });
    if (rc != 0) {
      fprintf(stderr, "[custom_kernels] hip_group_norm_qdq: unsupported "
                      "dtype=%d\n",
              hip_dtype);
      return -1;
    }
  } else
    switch (hip_dtype) {
  case HIP_DTYPE_FLOAT16:
    if (rounded) {
      launchGroupNorm<RoundedEpilogue<__half>>(
          hip_stream, input, scale, bias, residual, output, n, c, spatial,
          groups, channels_last, activation, alpha, epsilon, plan, workspace);
      break;
    }
    launchGroupNorm<__half>(hip_stream, input, scale, bias, residual, output,
                            n, c, spatial, groups, channels_last, activation,
                            alpha, epsilon, plan, workspace);
    break;
  case HIP_DTYPE_BFLOAT16:
    if (rounded) {
      launchGroupNorm<RoundedEpilogue<__hip_bfloat16>>(
          hip_stream, input, scale, bias, residual, output, n, c, spatial,
          groups, channels_last, activation, alpha, epsilon, plan, workspace);
      break;
    }
    launchGroupNorm<__hip_bfloat16>(hip_stream, input, scale, bias, residual,
                                    output, n, c, spatial, groups,
                                    channels_last, activation, alpha, epsilon,
                                    plan, workspace);
    break;
  case HIP_DTYPE_FLOAT32:
    launchGroupNorm<float>(hip_stream, input, scale, bias, residual, output, n,
                           c, spatial, groups, channels_last, activation,
                           alpha, epsilon, plan, workspace);
    break;
  default:
    launchGroupNorm<double>(hip_stream, input, scale, bias, residual, output,
                            n, c, spatial, groups, channels_last, activation,
                            alpha, epsilon, plan, workspace);
    break;
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_group_norm launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

} // namespace

extern "C" int hip_group_norm_ex(void *stream, const void *input,
                                 const void *scale, const void *bias,
                                 const void *residual, void *output, int64_t n,
                                 int64_t c, int64_t spatial, int64_t groups,
                                 int channels_last, int activation, float alpha,
                                 float epsilon, void *workspace,
                                 size_t workspace_bytes, int hip_dtype) {
  switch (hip_dtype) {
  case HIP_DTYPE_FLOAT16:
  case HIP_DTYPE_BFLOAT16:
  case HIP_DTYPE_FLOAT32:
  case HIP_DTYPE_FLOAT64:
    return groupNorm(stream, input, scale, bias, residual, output, n, c,
                     spatial, groups, channels_last, activation, alpha, epsilon,
                     workspace, workspace_bytes, hip_dtype, nullptr);
  default:
    fprintf(stderr, "[custom_kernels] hip_group_norm: unsupported dtype=%d\n",
            hip_dtype);
    return -1;
  }
}

extern "C" int hip_group_norm_qdq(void *stream, const void *input,
                                  const void *scale, const void *bias,
                                  void *output, int64_t n, int64_t c,
                                  int64_t spatial, int64_t groups,
                                  int channels_last, int activation,
                                  float epsilon, void *workspace,
                                  size_t workspace_bytes, int hip_dtype,
                                  const hip_qdq_io_t *io) {
  if (!io || !(io->in_scale > 0.0f) || !(io->out_scale > 0.0f)) {
    fprintf(stderr,
            "[custom_kernels] hip_group_norm_qdq: missing or non-positive "
            "scale\n");
    return -1;
  }
  // The quantized form has the norm's own activations only.
  if (activation != HIP_GROUP_NORM_ACT_NONE &&
      activation != HIP_GROUP_NORM_ACT_SILU) {
    fprintf(stderr,
            "[custom_kernels] hip_group_norm_qdq: unsupported activation=%d\n",
            activation);
    return -1;
  }
  return groupNorm(stream, input, scale, bias, nullptr, output, n, c, spatial,
                   groups, channels_last, activation, 0.0f, epsilon, workspace,
                   workspace_bytes, hip_dtype, io);
}
#endif // !defined(HIP_EP_DEVICE_ONLY)
