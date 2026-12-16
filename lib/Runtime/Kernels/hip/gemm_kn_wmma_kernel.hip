/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// Dense f16 GEMM for the shapes where it beats hipBLASLt:
//   C[M, N] = A[M, K] @ B[K, N] (+ bias[N]), row-major, f32 accumulation.
// B stays in its [K, N] layout. A table of measured (M, N, K) points picks
// the tile; every other problem returns -1 so the caller keeps hipBLASLt.
// Points are exact: a few rows past a tile multiple add a nearly empty wave
// of workgroups (M = 2100 at N = K = 640 takes 82 us against 43 us at 2048).
//
// Only the gfx11 WMMA encoding has a body, and the table is filled for
// gfx1151 only, where it was measured.

#include "hip_arch_compat.h"
#include "hip_custom_kernels.h"

#include <climits>
#include <cstdint>
#include <cstring>
#include <hip/hip_runtime.h>

#if defined(__HIP_DEVICE_COMPILE__) && HIPDNN_HAS_WMMA && !HIPDNN_WMMA_GFX12
#define GEMM_KN_HAS_WMMA 1
#else
#define GEMM_KN_HAS_WMMA 0
#endif

namespace {

typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));

constexpr int kBK = 32; // K per LDS tile

#if GEMM_KN_HAS_WMMA
// M tiles per raster band: the workgroups that share a B tile run back to
// back.
constexpr int kGroupM = 4;

// 16 consecutive K of one LDS row as a WMMA fragment.
__device__ __forceinline__ u32x8 loadFrag(const _Float16 *p) {
  const u32x4 lo = *reinterpret_cast<const u32x4 *>(p);
  const u32x4 hi = *reinterpret_cast<const u32x4 *>(p + 8);
  return __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7);
}

// The builtin takes _Float16 vectors, and gfx11 true16 codegen re-packs every
// element of A and B before each WMMA. Passing dwords through asm avoids it.
// A and B never come from a WMMA result, so the gfx11 WMMA-to-WMMA source
// hazard the compiler would otherwise pad cannot occur.
__device__ __forceinline__ void wmmaF16(float8 &c, const u32x8 &a,
                                        const u32x8 &b) {
  asm("v_wmma_f32_16x16x16_f16 %0, %1, %2, %0" : "+v"(c) : "v"(a), "v"(b));
}
#endif

// BM x BN tile over WAVES_M x WAVES_N waves, double-buffered LDS with one
// register-prefetched stage. A thread loads 8 columns of two adjacent K rows
// of B and stores each (k, k+1) pair as one dword of the K-contiguous LDS row
// the B fragment reads; a wave covers 8 row pairs x 4 column chunks, 64
// contiguous bytes per global row. The output tile goes through LDS in
// 64-column slices and leaves as 16-byte row segments.
template <int BM, int BN, int WAVES_M, int WAVES_N>
__global__ __launch_bounds__(WAVES_M *WAVES_N * 32) void gemmKnKernel(
    const _Float16 *__restrict__ A, const _Float16 *__restrict__ B,
    const _Float16 *__restrict__ bias, _Float16 *__restrict__ C, int M, int N,
    int K) {
#if GEMM_KN_HAS_WMMA
  constexpr int kThreads = WAVES_M * WAVES_N * 32;
  constexpr int kLdk = kBK + 8; // halves; odd multiple of 16 B
  constexpr int kWm = BM / WAVES_M / 16;
  constexpr int kWn = BN / WAVES_N / 16;
  constexpr int kVecRow = kBK / 8;
  constexpr int kLoadsA = BM * kVecRow / kThreads;
  constexpr int kPairs = kBK / 2, kChunks = BN / 8;
  constexpr int kPairsPerWave = 8, kChunksPerWave = 32 / kPairsPerWave;
  constexpr int kTasksB = kPairs * kChunks / kThreads;
  static_assert(BM * kVecRow % kThreads == 0, "");
  static_assert(kPairs % kPairsPerWave == 0 && kChunks % kChunksPerWave == 0 &&
                    kPairs * kChunks % kThreads == 0 && kTasksB > 0,
                "");

  __shared__ __align__(16) _Float16 As[2][BM][kLdk];
  __shared__ __align__(16) _Float16 Bs[2][BN][kLdk];

  const int tid = threadIdx.x;
  const int wave = tid / 32;
  const int lane16 = tid % 16;
  const int pair = (tid % 32) / 16;
  const int waveM = wave / WAVES_N;
  const int waveN = wave % WAVES_N;

  const int tilesM = (M + BM - 1) / BM, tilesN = N / BN;
  const int pid = blockIdx.x, band = kGroupM * tilesN;
  const int firstM = (pid / band) * kGroupM;
  const int groupSize = min(tilesM - firstM, kGroupM);
  const int m0 = (firstM + (pid % band) % groupSize) * BM;
  const int n0 = ((pid % band) / groupSize) * BN;

  half8 ra[kLoadsA];
  u32x4 rk0[kTasksB], rk1[kTasksB];
  auto taskPair = [](int v) {
    return v % kPairsPerWave +
           kPairsPerWave * ((v / 32) % (kPairs / kPairsPerWave));
  };
  auto taskChunk = [](int v) {
    return (v / kPairsPerWave) % kChunksPerWave +
           kChunksPerWave * (v / (32 * (kPairs / kPairsPerWave)));
  };
  auto loadGlobal = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int v = tid + i * kThreads;
      const int r = v / kVecRow, c = (v % kVecRow) * 8;
      // Rows past M load row M-1; their results are never stored.
      const int m = min(m0 + r, M - 1);
      ra[i] = *reinterpret_cast<const half8 *>(A + (size_t)m * K + k0 + c);
    }
#pragma unroll
    for (int i = 0; i < kTasksB; ++i) {
      const int v = tid + i * kThreads;
      const int k = k0 + 2 * taskPair(v), n = n0 + 8 * taskChunk(v);
      const _Float16 *p = B + (size_t)k * N + n;
      rk0[i] = *reinterpret_cast<const u32x4 *>(p);
      rk1[i] = *reinterpret_cast<const u32x4 *>(p + N);
    }
  };
  auto storeLds = [&](int buf) {
#pragma unroll
    for (int i = 0; i < kLoadsA; ++i) {
      const int v = tid + i * kThreads;
      *reinterpret_cast<half8 *>(&As[buf][v / kVecRow][(v % kVecRow) * 8]) =
          ra[i];
    }
#pragma unroll
    for (int i = 0; i < kTasksB; ++i) {
      const int v = tid + i * kThreads;
      const int row = 8 * taskChunk(v), kp = 2 * taskPair(v);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        *reinterpret_cast<uint32_t *>(&Bs[buf][row + 2 * j][kp]) =
            __builtin_amdgcn_perm(rk1[i][j], rk0[i][j], 0x05040100u);
        *reinterpret_cast<uint32_t *>(&Bs[buf][row + 2 * j + 1][kp]) =
            __builtin_amdgcn_perm(rk1[i][j], rk0[i][j], 0x07060302u);
      }
    }
  };

  float8 acc[kWm][kWn];
#pragma unroll
  for (int i = 0; i < kWm; ++i)
#pragma unroll
    for (int j = 0; j < kWn; ++j)
      acc[i][j] = (float8)0.0f;

  loadGlobal(0);
  storeLds(0);
  HIPDNN_LDS_BARRIER();
  int cur = 0;
  const int kTiles = K / kBK;
  for (int kt = 0; kt < kTiles; ++kt) {
    const bool more = kt + 1 < kTiles;
    if (more)
      loadGlobal((kt + 1) * kBK);
#pragma unroll
    for (int kk = 0; kk < kBK; kk += 16) {
      u32x8 a[kWm], b[kWn];
#pragma unroll
      for (int i = 0; i < kWm; ++i)
        a[i] = loadFrag(&As[cur][waveM * kWm * 16 + i * 16 + lane16][kk]);
#pragma unroll
      for (int j = 0; j < kWn; ++j)
        b[j] = loadFrag(&Bs[cur][waveN * kWn * 16 + j * 16 + lane16][kk]);
#pragma unroll
      for (int i = 0; i < kWm; ++i)
#pragma unroll
        for (int j = 0; j < kWn; ++j)
          wmmaF16(acc[i][j], a[i], b[j]);
    }
    if (more)
      storeLds(cur ^ 1);
    HIPDNN_LDS_BARRIER();
    cur ^= 1;
  }

  // The K loop ends on a barrier, so the A buffers are free.
  constexpr int kSlice = BN < 64 ? BN : 64, kLdc = kSlice + 8;
  static_assert(BM * kLdc <= 2 * BM * kLdk, "");
  _Float16 *stage = &As[0][0][0];
#pragma unroll
  for (int c0 = 0; c0 < BN; c0 += kSlice) {
    if (c0 > 0)
      HIPDNN_LDS_BARRIER();
#pragma unroll
    for (int j = 0; j < kWn; ++j) {
      const int lc = waveN * kWn * 16 + j * 16 + lane16;
      if (lc < c0 || lc >= c0 + kSlice)
        continue;
      const float bv = bias ? (float)bias[n0 + lc] : 0.0f;
#pragma unroll
      for (int i = 0; i < kWm; ++i)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int lr =
              waveM * kWm * 16 + i * 16 + hipdnn_wmma_acc_row(pair, e);
          stage[lr * kLdc + lc - c0] = (_Float16)(acc[i][j][e] + bv);
        }
    }
    HIPDNN_LDS_BARRIER();
    constexpr int kChunksPerRow = kSlice / 8;
    static_assert(BM * kChunksPerRow % kThreads == 0, "");
#pragma unroll
    for (int q0 = 0; q0 < BM * kChunksPerRow; q0 += kThreads) {
      const int q = q0 + tid, r = q / kChunksPerRow;
      const int c = (q % kChunksPerRow) * 8;
      const u32x4 v = *reinterpret_cast<const u32x4 *>(stage + r * kLdc + c);
      if (m0 + r < M)
        *reinterpret_cast<u32x4 *>(C + (size_t)(m0 + r) * N + n0 + c0 + c) =
            v;
    }
  }
#else
  (void)A;
  (void)B;
  (void)bias;
  (void)C;
  (void)M;
  (void)N;
  (void)K;
#endif
}

using Launch = void (*)(hipStream_t, const _Float16 *, const _Float16 *,
                        const _Float16 *, _Float16 *, int, int, int);

template <int BM, int BN, int WAVES_M, int WAVES_N>
void launchKn(hipStream_t s, const _Float16 *A, const _Float16 *B,
              const _Float16 *bias, _Float16 *C, int M, int N, int K) {
  const unsigned blocks =
      static_cast<unsigned>(((M + BM - 1) / BM) * (N / BN));
  hipLaunchKernelGGL((gemmKnKernel<BM, BN, WAVES_M, WAVES_N>), dim3(blocks),
                     dim3(WAVES_M * WAVES_N * 32), 0, s, A, B, bias, C, M, N,
                     K);
}

// Measured against hipBLASLt (best of 32 heuristic algos, the way wrap_gemm
// and wrap_matmul call it) on gfx1151; rows are kept only where this kernel
// is faster. The tile must divide N.
struct KnPoint {
  int m, n, k;
  Launch launch;
};
constexpr KnPoint kGfx1151Points[] = {
    // 52 us vs 63 us (with or without the bias).
    {8192, 320, 320, launchKn<128, 64, 2, 2>},
    // 41-43 us vs 53-57 us.
    {2048, 640, 640, launchKn<256, 128, 2, 4>},
};

// gcnArchName may carry feature suffixes ("gfx1151:xnack-").
bool gfx1151Device() {
  constexpr int kMaxCachedDevices = 16;
  // 0 == not probed yet, 1 == no, 2 == yes.
  static int cached[kMaxCachedDevices] = {};
  auto probe = [](int d) {
    hipDeviceProp_t p;
    if (hipGetDeviceProperties(&p, d) != hipSuccess)
      return false;
    return std::strncmp(p.gcnArchName, "gfx1151", 7) == 0;
  };
  int dev = 0;
  if (hipGetDevice(&dev) != hipSuccess || dev < 0)
    return false;
  if (dev >= kMaxCachedDevices)
    return probe(dev);
  if (cached[dev] == 0)
    cached[dev] = probe(dev) ? 2 : 1;
  return cached[dev] == 2;
}

bool aligned16(const void *p) {
  return (reinterpret_cast<uintptr_t>(p) & 15) == 0;
}

} // namespace

extern "C" int hip_gemm_kn_wmma_f16(void *stream, const void *A, const void *B,
                                    const void *bias, void *C, int64_t M,
                                    int64_t N, int64_t K) {
  if (M <= 0 || M > INT_MAX || K % kBK != 0 || !A || !B || !C ||
      !aligned16(A) || !aligned16(B) || !aligned16(C))
    return -1;
  const KnPoint *point = nullptr;
  for (const KnPoint &p : kGfx1151Points)
    if (p.m == M && p.n == N && p.k == K)
      point = &p;
  if (!point || !gfx1151Device())
    return -1;
  hipStream_t s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  point->launch(s, static_cast<const _Float16 *>(A),
                static_cast<const _Float16 *>(B),
                static_cast<const _Float16 *>(bias), static_cast<_Float16 *>(C),
                static_cast<int>(M), static_cast<int>(N), static_cast<int>(K));
  return static_cast<int>(hipGetLastError());
}
