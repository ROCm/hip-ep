/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include "hip_custom_kernels.h"

// fp16 GEMV out[N] = a[K] . B[K, N], B row-major (N contiguous), for the
// single-row MatMuls of a decode step, from narrow MoE routers (K=2880, N=128)
// to dense projections (N up to 16K).
//
// Each workgroup owns LANES_N * kVec columns over all of K: LANES_N lanes each
// load one 16-byte vector (8 columns) of a row, kThreads / LANES_N row groups
// stride over K, and the row groups reduce through LDS. Every workgroup reads
// the same rows, so a row's 2*N bytes are fetched from DRAM once and served to
// the rest from L2. Wider outputs take more lanes per row so the workgroup
// count, and with it the number of busy CUs, grows more slowly than N.
static constexpr int kVec = 8;
static constexpr int kThreads = 256;
// Reduction scratch of the widest tile shape: kRows * (kCols + 1) floats is
// largest at LANES_N = 1.
static constexpr int kRedFloats = kThreads * (kVec + 1);

__device__ __forceinline__ void gemv_f16_row_dot(const __half* __restrict__ a,
                                                 const __half* __restrict__ B,
                                                 int K, int N, int col, int rg,
                                                 int rows, float (&acc)[kVec]) {
#pragma unroll
  for (int v = 0; v < kVec; v++) acc[v] = 0.0f;
  if (col >= N) return;
#pragma unroll 4
  for (int k = rg; k < K; k += rows) {
    const float av = __half2float(a[k]);
    const uint4 w =
        *reinterpret_cast<const uint4*>(B + static_cast<size_t>(k) * N + col);
    const __half2* h = reinterpret_cast<const __half2*>(&w);
#pragma unroll
    for (int v = 0; v < kVec / 2; v++) {
      const float2 f = __half22float2(h[v]);
      acc[2 * v] += av * f.x;
      acc[2 * v + 1] += av * f.y;
    }
  }
}

// hip.swiglu's plain fp16 arithmetic on fp16-rounded products.
__device__ __forceinline__ __half gemv_swiglu(__half g, __half u) {
  const float gate = __half2float(g);
  const float up = __half2float(u);
  float sig = 1.0f / (1.0f + expf(-gate));
  sig = __half2float(__float2half(sig));
  float act = gate * sig;
  act = __half2float(__float2half(act));
  return __float2half(act * up);
}

// One workgroup's tile: columns [tile * kCols, (tile + 1) * kCols) of
// out = a . B over all of K. SILU also reads B2 and writes
// swiglu(a . B, a . B2) instead.
template <int LANES_N, bool SILU>
__device__ __forceinline__ void gemv_f16_kn_tile(
    const __half* __restrict__ a, const __half* __restrict__ B,
    const __half* __restrict__ B2, __half* __restrict__ out, int K, int N,
    int tile, float* red) {
  constexpr int kRows = kThreads / LANES_N;
  constexpr int kCols = kVec * LANES_N;
  constexpr int kStride = kCols + 1;
  const int ln = threadIdx.x % LANES_N;
  const int rg = threadIdx.x / LANES_N;
  const int col = (tile * LANES_N + ln) * kVec;

  float acc[kVec];
  gemv_f16_row_dot(a, B, K, N, col, rg, kRows, acc);
#pragma unroll
  for (int v = 0; v < kVec; v++) red[rg * kStride + ln * kVec + v] = acc[v];
  float* red2 = red + kRows * kStride;
  if constexpr (SILU) {
    gemv_f16_row_dot(a, B2, K, N, col, rg, kRows, acc);
#pragma unroll
    for (int v = 0; v < kVec; v++) red2[rg * kStride + ln * kVec + v] = acc[v];
  }
  __syncthreads();
  for (int i = threadIdx.x; i < kCols; i += blockDim.x) {
    float s = 0.0f;
    for (int r = 0; r < kRows; r++) s += red[r * kStride + i];
    const int c = tile * kCols + i;
    if (c >= N) continue;
    if constexpr (SILU) {
      float s2 = 0.0f;
      for (int r = 0; r < kRows; r++) s2 += red2[r * kStride + i];
      out[c] = gemv_swiglu(__float2half(s), __float2half(s2));
    } else {
      out[c] = __float2half(s);
    }
  }
}

template <int LANES_N>
__global__ void __launch_bounds__(kThreads)
gemv_f16_kn_kernel(const __half* __restrict__ a, const __half* __restrict__ B,
                   __half* __restrict__ out, int K, int N) {
  __shared__ float red[kRedFloats];
  gemv_f16_kn_tile<LANES_N, false>(a, B, nullptr, out, K, N, blockIdx.x, red);
}

// From N=1024 a workgroup owns 128 or 256 columns: with DRAM-cold weights
// these widths stay within ~4% of the best measured width at every N tried
// (1024..12288, K=1024..3584), while 8 lanes falls to ~180 GB/s for N>=4096.
// Power-of-two N prefers the wider tile, presumably because the 2*N-byte
// row stride aliases DRAM channels when 16 lanes split a row.
static int gemv_lanes(int64_t N) {
  const bool pow2_n = (N & (N - 1)) == 0;
  if (N <= 32) return 1;
  if (N <= 128) return 2;
  if (N <= 256) return 4;
  if (N <= 512) return 8;
  if (pow2_n && N >= 2048) return 32;
  return 16;
}

template <int LANES_N>
static void launch_gemv_f16_kn(hipStream_t s, const __half* a, const __half* B,
                               __half* out, int64_t K, int64_t N) {
  constexpr int kCols = kVec * LANES_N;
  const unsigned grid = static_cast<unsigned>((N + kCols - 1) / kCols);
  hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_f16_kn_kernel<LANES_N>), dim3(grid),
                     dim3(kThreads), 0, s, a, B, out, static_cast<int>(K),
                     static_cast<int>(N));
}

static bool gemv_supported(const void* B, int64_t K, int64_t N) {
  return K > 0 && N > 0 && K <= INT32_MAX && N <= INT32_MAX &&
         (N % kVec) == 0 && (reinterpret_cast<uintptr_t>(B) % 16) == 0;
}

extern "C" int hip_gemv_f16_kn(void* stream, const void* a, const void* B,
                               void* out, int64_t K, int64_t N) {
  if (!gemv_supported(B, K, N)) {
    fprintf(stderr, "[custom_kernels] hip_gemv_f16_kn: unsupported K=%lld "
                    "N=%lld (N must be a multiple of %d, B 16-byte aligned)\n",
            (long long)K, (long long)N, kVec);
    return -1;
  }
  hipStream_t s = static_cast<hipStream_t>(stream);
  const auto* pa = static_cast<const __half*>(a);
  const auto* pB = static_cast<const __half*>(B);
  auto* po = static_cast<__half*>(out);
  (void)hipGetLastError();
  switch (gemv_lanes(N)) {
  case 1: launch_gemv_f16_kn<1>(s, pa, pB, po, K, N); break;
  case 2: launch_gemv_f16_kn<2>(s, pa, pB, po, K, N); break;
  case 4: launch_gemv_f16_kn<4>(s, pa, pB, po, K, N); break;
  case 8: launch_gemv_f16_kn<8>(s, pa, pB, po, K, N); break;
  case 32: launch_gemv_f16_kn<32>(s, pa, pB, po, K, N); break;
  default: launch_gemv_f16_kn<16>(s, pa, pB, po, K, N); break;
  }
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_gemv_f16_kn failed: %s\n",
            hipGetErrorString(e));
    return static_cast<int>(e);
  }
  return 0;
}

static constexpr int kMaxGroupSegments = 4;

// A group mixes segments of different widths, and the narrow-tile choice of
// gemv_lanes for a wide non-power-of-two segment leaves the tail of the launch
// short of workgroups; 256-column tiles for every wide segment measured
// 6-15% faster across the grouped decode projections tried.
static int gemv_group_lanes(int64_t N) {
  return N >= 2048 ? 32 : gemv_lanes(N);
}

// Workgroups [first_tile[s], first_tile[s + 1]) serve segment s. Segments are
// laid out widest tile first: the dispatcher hands workgroups to CUs in
// launch order, so the large tiles spread evenly over the CUs and the small
// tiles fill in behind them instead of displacing a large tile onto an
// already loaded CU.
struct GemvGroupArgs {
  const __half* B[kMaxGroupSegments];
  __half* out[kMaxGroupSegments];
  int N[kMaxGroupSegments];
  int lanes[kMaxGroupSegments];
  int first_tile[kMaxGroupSegments + 1];
  int nseg;
};

template <bool SILU>
__global__ void __launch_bounds__(kThreads)
gemv_f16_kn_group_kernel(const __half* __restrict__ a, GemvGroupArgs g, int K) {
  __shared__ float red[SILU ? 2 * kRedFloats : kRedFloats];
  int s = 0;
  while (s + 1 < g.nseg && static_cast<int>(blockIdx.x) >= g.first_tile[s + 1])
    ++s;
  const int tile = blockIdx.x - g.first_tile[s];
  const __half* B2 = SILU ? g.B[1] : nullptr;
  switch (g.lanes[s]) {
  case 1: gemv_f16_kn_tile<1, SILU>(a, g.B[s], B2, g.out[s], K, g.N[s], tile, red); break;
  case 2: gemv_f16_kn_tile<2, SILU>(a, g.B[s], B2, g.out[s], K, g.N[s], tile, red); break;
  case 4: gemv_f16_kn_tile<4, SILU>(a, g.B[s], B2, g.out[s], K, g.N[s], tile, red); break;
  case 8: gemv_f16_kn_tile<8, SILU>(a, g.B[s], B2, g.out[s], K, g.N[s], tile, red); break;
  case 32: gemv_f16_kn_tile<32, SILU>(a, g.B[s], B2, g.out[s], K, g.N[s], tile, red); break;
  default: gemv_f16_kn_tile<16, SILU>(a, g.B[s], B2, g.out[s], K, g.N[s], tile, red); break;
  }
}

extern "C" int hip_gemv_f16_kn_group(void* stream, const void* a, int64_t K,
                                     int64_t nseg, const void* const* B,
                                     void* const* out, const int64_t* N,
                                     int64_t silu) {
  if (nseg < 1 || nseg > kMaxGroupSegments || (silu && (nseg != 2 || N[0] != N[1])))
    return 1;
  for (int64_t i = 0; i < nseg; ++i)
    if (!gemv_supported(B[i], K, N[i]) || !out[silu ? 0 : i])
      return 1;
  GemvGroupArgs g = {};
  // silu_mul runs as one segment whose tiles also read the second weight.
  g.nseg = silu ? 1 : static_cast<int>(nseg);
  int order[kMaxGroupSegments] = {0, 1, 2, 3};
  std::stable_sort(order, order + g.nseg, [&](int x, int y) {
    return gemv_group_lanes(N[x]) > gemv_group_lanes(N[y]);
  });
  int64_t tiles = 0;
  for (int i = 0; i < g.nseg; ++i) {
    const int src = order[i];
    g.B[i] = static_cast<const __half*>(B[src]);
    g.out[i] = static_cast<__half*>(out[src]);
    g.N[i] = static_cast<int>(N[src]);
    g.lanes[i] = gemv_group_lanes(N[src]);
    g.first_tile[i] = static_cast<int>(tiles);
    const int64_t cols = static_cast<int64_t>(kVec) * g.lanes[i];
    tiles += (g.N[i] + cols - 1) / cols;
  }
  g.first_tile[g.nseg] = static_cast<int>(tiles);
  if (silu) g.B[1] = static_cast<const __half*>(B[1]);
  hipStream_t s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  const dim3 grid(static_cast<unsigned>(tiles));
  if (silu)
    hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_f16_kn_group_kernel<true>), grid,
                       dim3(kThreads), 0, s, static_cast<const __half*>(a), g,
                       static_cast<int>(K));
  else
    hipLaunchKernelGGL(HIP_KERNEL_NAME(gemv_f16_kn_group_kernel<false>), grid,
                       dim3(kThreads), 0, s, static_cast<const __half*>(a), g,
                       static_cast<int>(K));
  const hipError_t e = hipGetLastError();
  if (e != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_gemv_f16_kn_group failed: %s\n",
            hipGetErrorString(e));
    return -1;
  }
  return 0;
}
