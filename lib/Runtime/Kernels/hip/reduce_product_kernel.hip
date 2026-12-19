/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * hip_reduce_product: the sum or the mean of an elementwise product along one
 * run of adjacent axes,
 *
 *   output[kept] = scale * sum over the run of lhs[...] * rhs[...]
 *
 * in one kernel, so the product tensor is never written. The operands
 * broadcast against each other under the NumPy rules. Along the reduced run
 * each has either the broadcast extents or extent 1 throughout, so stepping
 * through the run is one stride per operand (0 for a broadcast one), and the
 * kept axes give each output element one base offset per operand.
 *
 * Products are formed and accumulated in fp32 for f16 and f32 alike.
 *
 * Two kernels, picked by the length of the run:
 *   thread  one thread per output element, which walks its run. For short
 *           runs: a block per element would spend its time on the launch of
 *           the blocks and the reduction tree, not on the few products.
 *   block   one block per output element, the threads stride the run and
 *           their partial sums are reduced through shared memory. The block
 *           is sized to the run.
 */

#include "hip_custom_kernels.h"
#include "debug_log.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <climits>
#include <cstdint>
#include <cstdio>

namespace {

constexpr int kRpMaxRank = 8;
constexpr int kRpBlock = 256;
// Runs up to this length take the thread kernel.
constexpr int64_t kRpThreadMaxRun = 128;
// The block kernel's smallest block and the products a thread of it should
// have before the block grows.
constexpr int kRpMinBlock = 32;
constexpr int kRpProductsPerThread = 16;
// Threads a launch over a contiguous run should have in total.
constexpr int64_t kRpMinThreads = 65536;

// What an output element needs to find its products. Index arithmetic is in
// IndexT: 32-bit when every offset fits, which the launcher checks.
template <typename IndexT> struct RpPlan {
  int keptRank;                  // axes outside the run
  IndexT keptDims[kRpMaxRank];   // their broadcast extents, in order
  IndexT lhsStride[kRpMaxRank];  // offset per step of a kept axis, 0 where
  IndexT rhsStride[kRpMaxRank];  // the operand is broadcast
  IndexT lhsStep, rhsStep;       // offset per step of the run
  IndexT run;                    // elements of the run
  IndexT outputs;                // output elements
  float scale;                   // 1 for a sum, 1 / run for a mean
  bool square;                   // lhs and rhs are one buffer, read alike
};

__device__ inline float rp_load(const float* p) { return *p; }
__device__ inline float rp_load(const __half* p) { return __half2float(*p); }
__device__ inline void rp_store(float* p, float v) { *p = v; }
__device__ inline void rp_store(__half* p, float v) { *p = __float2half(v); }
// One product as the separate multiply writes it: rounded to the element
// type, so a product outside the fp16 range is the infinity it was there.
__device__ inline float rp_product(const float*, float x, float y) {
  return x * y;
}
__device__ inline float rp_product(const __half*, float x, float y) {
  return __half2float(__float2half(x * y));
}

// The offsets of output element `out` in the two operands.
template <typename IndexT>
__device__ inline void rp_bases(const RpPlan<IndexT>& p, IndexT out,
                                IndexT& lhsBase, IndexT& rhsBase) {
  lhsBase = 0;
  rhsBase = 0;
  for (int d = p.keptRank - 1; d >= 0; --d) {
    const IndexT q = out / p.keptDims[d];
    const IndexT coord = out - q * p.keptDims[d];
    lhsBase += coord * p.lhsStride[d];
    rhsBase += coord * p.rhsStride[d];
    out = q;
  }
}

template <typename T, typename IndexT>
__global__ void __launch_bounds__(kRpBlock)
reduce_product_thread_kernel(const T* __restrict__ lhs,
                             const T* __restrict__ rhs, T* __restrict__ output,
                             RpPlan<IndexT> p) {
  const IndexT out = IndexT(blockIdx.x) * blockDim.x + threadIdx.x;
  if (out >= p.outputs)
    return;
  IndexT lhsBase, rhsBase;
  rp_bases(p, out, lhsBase, rhsBase);
  const T* a = lhs + lhsBase;
  const T* b = rhs + rhsBase;
  float sum = 0.0f;
  for (IndexT r = 0; r < p.run; ++r) {
    const float x = rp_load(a + r * p.lhsStep);
    const float y = p.square ? x : rp_load(b + r * p.rhsStep);
    sum += rp_product(a, x, y);
  }
  rp_store(output + out, sum * p.scale);
}

template <typename T, typename IndexT>
__global__ void __launch_bounds__(kRpBlock)
reduce_product_block_kernel(const T* __restrict__ lhs,
                            const T* __restrict__ rhs, T* __restrict__ output,
                            RpPlan<IndexT> p) {
  __shared__ float partial[kRpBlock];
  const IndexT out = IndexT(blockIdx.x);
  IndexT lhsBase, rhsBase;
  rp_bases(p, out, lhsBase, rhsBase);
  const T* a = lhs + lhsBase;
  const T* b = rhs + rhsBase;
  float sum = 0.0f;
  for (IndexT r = threadIdx.x; r < p.run; r += blockDim.x) {
    const float x = rp_load(a + r * p.lhsStep);
    const float y = p.square ? x : rp_load(b + r * p.rhsStep);
    sum += rp_product(a, x, y);
  }
  partial[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s)
      partial[threadIdx.x] += partial[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0)
    rp_store(output + out, partial[0] * p.scale);
}

template <typename T> struct RpTag { using type = T; };

// The broadcast shape and the per-operand strides, in 64 bits.
struct RpLayout {
  int rank = 0;
  int64_t shape[kRpMaxRank];
  int64_t lhsStride[kRpMaxRank];
  int64_t rhsStride[kRpMaxRank];
  int64_t lhsElements = 1, rhsElements = 1;
};

// Strides of `shape` (rank `rank`) aligned to the trailing axes of a
// broadcast shape of rank `to`; 0 on an axis the operand does not have or
// has with extent 1.
void rp_strides(const int64_t* shape, int rank, int to, int64_t* strides,
                int64_t& elements) {
  elements = 1;
  for (int d = to - 1; d >= 0; --d) {
    const int own = d - (to - rank);
    const int64_t extent = own >= 0 ? shape[own] : 1;
    strides[d] = extent == 1 ? 0 : elements;
    elements *= extent;
  }
}

bool rp_layout(const int64_t* lhs_shape, int lhs_rank, const int64_t* rhs_shape,
               int rhs_rank, RpLayout& l) {
  if (lhs_rank < 0 || rhs_rank < 0 || lhs_rank > kRpMaxRank ||
      rhs_rank > kRpMaxRank)
    return false;
  l.rank = lhs_rank > rhs_rank ? lhs_rank : rhs_rank;
  for (int d = 0; d < l.rank; ++d) {
    const int a = d - (l.rank - lhs_rank), b = d - (l.rank - rhs_rank);
    const int64_t x = a >= 0 ? lhs_shape[a] : 1;
    const int64_t y = b >= 0 ? rhs_shape[b] : 1;
    if (x < 0 || y < 0 || (x != y && x != 1 && y != 1))
      return false;
    l.shape[d] = x == 1 ? y : x;
  }
  rp_strides(lhs_shape, lhs_rank, l.rank, l.lhsStride, l.lhsElements);
  rp_strides(rhs_shape, rhs_rank, l.rank, l.rhsStride, l.rhsElements);
  return true;
}

template <typename T, typename IndexT>
int rp_launch(hipStream_t stream, const void* lhs, const void* rhs,
              void* output, const RpLayout& l, int first_axis, int num_axes,
              int step_axis, int64_t run, int64_t outputs, bool mean) {
  RpPlan<IndexT> p{};
  for (int d = 0; d < l.rank; ++d) {
    if (d >= first_axis && d < first_axis + num_axes)
      continue;
    p.keptDims[p.keptRank] = static_cast<IndexT>(l.shape[d]);
    p.lhsStride[p.keptRank] = static_cast<IndexT>(l.lhsStride[d]);
    p.rhsStride[p.keptRank] = static_cast<IndexT>(l.rhsStride[d]);
    ++p.keptRank;
  }
  // The run is row-major inside each operand that has it, so one step of it
  // is the stride of its innermost axis that has more than one element.
  p.lhsStep = static_cast<IndexT>(l.lhsStride[step_axis]);
  p.rhsStep = static_cast<IndexT>(l.rhsStride[step_axis]);
  p.run = static_cast<IndexT>(run);
  p.outputs = static_cast<IndexT>(outputs);
  p.scale = mean ? 1.0f / static_cast<float>(run) : 1.0f;
  p.square = lhs == rhs && l.lhsElements == l.rhsElements;
  for (int d = 0; p.square && d < l.rank; ++d)
    p.square = l.lhsStride[d] == l.rhsStride[d];

  (void)hipGetLastError();
  const T* a = static_cast<const T*>(lhs);
  const T* b = static_cast<const T*>(rhs);
  T* y = static_cast<T*>(output);
  if (run <= kRpThreadMaxRun) {
    const int64_t grid = (outputs + kRpBlock - 1) / kRpBlock;
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(reduce_product_thread_kernel<T, IndexT>),
        dim3(static_cast<unsigned>(grid)), dim3(kRpBlock), 0, stream, a, b, y,
        p);
  } else {
    // A power-of-two block (the reduction tree halves it) of about
    // kRpProductsPerThread products per thread: a full block on a run of a
    // few hundred elements leaves each thread two or three products and
    // spends the time on the tree.
    int threads = kRpMinBlock;
    while (threads < kRpBlock &&
           static_cast<int64_t>(threads) * kRpProductsPerThread < run)
      threads *= 2;
    // Few output elements with a contiguous run: the small blocks would leave
    // the device short of threads, and a wider block reads the same lines.
    const bool contiguous = l.lhsStride[step_axis] <= 1 &&
                            l.rhsStride[step_axis] <= 1;
    while (contiguous && threads < kRpBlock &&
           outputs * threads < kRpMinThreads)
      threads *= 2;
    hipLaunchKernelGGL(HIP_KERNEL_NAME(reduce_product_block_kernel<T, IndexT>),
                       dim3(static_cast<unsigned>(outputs)), dim3(threads), 0,
                       stream, a, b, y, p);
  }
  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_reduce_product launch failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

} // namespace

extern "C" int hip_reduce_product(void* stream, const void* lhs,
                                  const void* rhs, void* output,
                                  const int64_t* lhs_shape, int lhs_rank,
                                  const int64_t* rhs_shape, int rhs_rank,
                                  int first_axis, int num_axes, int mean,
                                  int hip_dtype) {
  if (!lhs || !rhs || !output || (lhs_rank > 0 && !lhs_shape) ||
      (rhs_rank > 0 && !rhs_shape)) {
    fprintf(stderr, "[custom_kernels] hip_reduce_product: null argument\n");
    return -1;
  }
  RpLayout l;
  if (!rp_layout(lhs_shape, lhs_rank, rhs_shape, rhs_rank, l) ||
      first_axis < 0 || num_axes < 1 || first_axis + num_axes > l.rank) {
    fprintf(stderr,
            "[custom_kernels] hip_reduce_product: shapes of rank %d and %d do "
            "not broadcast, or axes [%d, %d) are outside them\n",
            lhs_rank, rhs_rank, first_axis, first_axis + num_axes);
    return -1;
  }
  int64_t run = 1, outputs = 1;
  for (int d = 0; d < l.rank; ++d) {
    if (d >= first_axis && d < first_axis + num_axes)
      run *= l.shape[d];
    else
      outputs *= l.shape[d];
  }
  // The innermost axis of the run with more than one element: axes of extent
  // 1 do not move through an operand.
  int step_axis = first_axis + num_axes - 1;
  while (step_axis > first_axis && l.shape[step_axis] == 1)
    --step_axis;
  // Along the run an operand has the broadcast extents or is broadcast along
  // all of it; a mix has no single stride.
  for (const int64_t* strides : {l.lhsStride, l.rhsStride}) {
    bool full = true, unit = true;
    int64_t expected = strides[step_axis];
    for (int d = step_axis; d >= first_axis; --d) {
      if (l.shape[d] == 1)
        continue;
      unit &= strides[d] == 0;
      full &= strides[d] == expected;
      expected *= l.shape[d];
    }
    if (!full && !unit) {
      fprintf(stderr, "[custom_kernels] hip_reduce_product: an operand is "
                      "partly broadcast along the reduced axes\n");
      return -1;
    }
  }
  if (outputs == 0)
    return 0;
  if (run == 0) {
    // The sum of an empty slice is 0 and its mean is undefined; the fusion
    // does not create this form.
    fprintf(stderr, "[custom_kernels] hip_reduce_product: empty reduced "
                    "axes are not supported\n");
    return -1;
  }
  if (outputs > static_cast<int64_t>(INT_MAX) - kRpBlock) {
    fprintf(stderr,
            "[custom_kernels] hip_reduce_product: %lld output elements exceed "
            "the launch grid\n",
            (long long)outputs);
    return -1;
  }

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  // 32-bit index arithmetic when both operands and the run fit, the run with
  // room for the last step of a block's loop over it.
  const bool narrow = l.lhsElements <= INT_MAX && l.rhsElements <= INT_MAX &&
                      run <= static_cast<int64_t>(INT_MAX) - kRpBlock;
  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_reduce_product: dtype=%d rank=%d axes=[%d,%d) "
      "run=%lld outputs=%lld mean=%d kernel=%s index=%d\n",
      hip_dtype, l.rank, first_axis, first_axis + num_axes, (long long)run,
      (long long)outputs, mean, run <= kRpThreadMaxRun ? "thread" : "block",
      narrow ? 32 : 64);
  auto launch = [&](auto type, auto index) {
    using T = typename decltype(type)::type;
    using IndexT = typename decltype(index)::type;
    return rp_launch<T, IndexT>(hip_stream, lhs, rhs, output, l, first_axis,
                                num_axes, step_axis, run, outputs, mean != 0);
  };
  switch (hip_dtype) {
  case HIP_DTYPE_FLOAT32:
    return narrow ? launch(RpTag<float>{}, RpTag<int32_t>{})
                  : launch(RpTag<float>{}, RpTag<int64_t>{});
  case HIP_DTYPE_FLOAT16:
    return narrow ? launch(RpTag<__half>{}, RpTag<int32_t>{})
                  : launch(RpTag<__half>{}, RpTag<int64_t>{});
  default:
    fprintf(stderr, "[custom_kernels] hip_reduce_product: unsupported "
                    "dtype=%d\n",
            hip_dtype);
    return -1;
  }
}
