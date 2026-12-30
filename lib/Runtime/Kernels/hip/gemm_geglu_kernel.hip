/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// GEMM + bias + GEGLU in one WMMA kernel:
//   P = input[M, K] @ weight[K, 2H] + bias[2H]
//   output[m, j] = P[m, j] * gelu_erf(P[m, H + j]),   j < H
// Each workgroup accumulates the value columns [n0, n0 + 64) and the matching
// gate columns [H + n0, H + n0 + 64) of 256 rows, so P never leaves registers.
// The accumulators are f32; the output is rounded to f16 once.
//
// Only the gfx11 WMMA encoding has a body. The host entry returns -1 (use
// hip.gemm + hip.geglu) on every other device and on shapes outside the tile.

#include "hip_arch_compat.h"
#include "hip_custom_kernels.h"

#include <climits>
#include <cstdint>
#include <cstring>
#include <hip/hip_runtime.h>

#if defined(__HIP_DEVICE_COMPILE__) && HIPDNN_HAS_WMMA && !HIPDNN_WMMA_GFX12
#define GEMM_GEGLU_HAS_WMMA 1
#else
#define GEMM_GEGLU_HAS_WMMA 0
#endif

namespace {

typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));

constexpr int kBM = 256;    // rows per workgroup
constexpr int kBNV = 64;    // value (and gate) columns per workgroup
constexpr int kBK = 32;     // K per LDS tile
constexpr int kWavesM = 4;
constexpr int kWavesN = 2;
constexpr int kThreads = kWavesM * kWavesN * 32;

#if GEMM_GEGLU_HAS_WMMA
// M tiles per raster band: the workgroups that share a weight tile run
// back to back.
constexpr int kGroupM = 4;

__device__ __forceinline__ float geluErf(float g) {
  return 0.5f * g * (1.0f + erff(g * 0.70710678118654752440f));
}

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

// The weight stays in its [K, 2H] layout. A thread loads 8 columns of two
// adjacent K rows and stores each (k, k+1) pair as one dword of the
// K-contiguous LDS row the B fragment reads. A wave covers 8 row pairs x 4
// column chunks: 64 contiguous bytes per global row and the dword stores of
// one instruction over 16 LDS banks.
__global__ __launch_bounds__(kThreads) void gemmGegluKernel(
    const _Float16 *__restrict__ X, const _Float16 *__restrict__ W,
    const _Float16 *__restrict__ bias, _Float16 *__restrict__ Y, int M, int K,
    int H) {
#if GEMM_GEGLU_HAS_WMMA
  constexpr int kBN = 2 * kBNV;            // value rows, then gate rows
  constexpr int kLdk = kBK + 8;            // halves; odd multiple of 16 B
  constexpr int kWm = kBM / kWavesM / 16;  // A fragments per wave
  constexpr int kWnv = kBNV / kWavesN / 16; // value (and gate) fragments
  constexpr int kVecRow = kBK / 8;         // 16-byte vectors per A row
  constexpr int kLoadsA = kBM * kVecRow / kThreads;
  constexpr int kPairs = kBK / 2;          // K row pairs per tile
  constexpr int kChunks = kBN / 8;         // 8-column chunks per tile
  constexpr int kTasksB = kPairs * kChunks / kThreads;
  constexpr int kPairsPerWave = 8;
  constexpr int kChunksPerWave = 32 / kPairsPerWave;
  static_assert(kBM * kVecRow % kThreads == 0, "");
  static_assert(kPairs % kPairsPerWave == 0 && kChunks % kChunksPerWave == 0 &&
                    kPairs * kChunks % kThreads == 0,
                "");

  __shared__ __align__(16) _Float16 As[2][kBM][kLdk];
  __shared__ __align__(16) _Float16 Bs[2][kBN][kLdk];

  const int tid = threadIdx.x;
  const int wave = tid / 32;
  const int lane16 = tid % 16;
  const int pair = (tid % 32) / 16;
  const int waveM = wave / kWavesN;
  const int waveN = wave % kWavesN;

  const int tilesM = (M + kBM - 1) / kBM, tilesN = H / kBNV;
  const int pid = blockIdx.x, band = kGroupM * tilesN;
  const int firstM = (pid / band) * kGroupM;
  const int groupSize = min(tilesM - firstM, kGroupM);
  const int m0 = (firstM + (pid % band) % groupSize) * kBM;
  const int n0 = ((pid % band) / groupSize) * kBNV;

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
      ra[i] = *reinterpret_cast<const half8 *>(X + (size_t)m * K + k0 + c);
    }
#pragma unroll
    for (int i = 0; i < kTasksB; ++i) {
      const int v = tid + i * kThreads;
      const int ch = taskChunk(v);
      const int k = k0 + 2 * taskPair(v);
      const int n =
          ch < kBNV / 8 ? n0 + 8 * ch : H + n0 + 8 * (ch - kBNV / 8);
      const _Float16 *p = W + (size_t)k * (2 * H) + n;
      rk0[i] = *reinterpret_cast<const u32x4 *>(p);
      rk1[i] = *reinterpret_cast<const u32x4 *>(p + 2 * H);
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

  float8 acc[kWm][2 * kWnv];
#pragma unroll
  for (int i = 0; i < kWm; ++i)
#pragma unroll
    for (int j = 0; j < 2 * kWnv; ++j)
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
      u32x8 a[kWm], b[2 * kWnv];
#pragma unroll
      for (int i = 0; i < kWm; ++i)
        a[i] = loadFrag(&As[cur][waveM * kWm * 16 + i * 16 + lane16][kk]);
#pragma unroll
      for (int j = 0; j < 2 * kWnv; ++j) {
        const int row = (j < kWnv ? 0 : kBNV) + waveN * kWnv * 16 +
                        (j % kWnv) * 16 + lane16;
        b[j] = loadFrag(&Bs[cur][row][kk]);
      }
#pragma unroll
      for (int i = 0; i < kWm; ++i)
#pragma unroll
        for (int j = 0; j < 2 * kWnv; ++j)
          wmmaF16(acc[i][j], a[i], b[j]);
    }
    if (more)
      storeLds(cur ^ 1);
    HIPDNN_LDS_BARRIER();
    cur ^= 1;
  }

  // The K loop ends on a barrier, so the A buffers are free. The tile is
  // staged there and leaves as 16-byte row segments.
  constexpr int kLdy = kBNV + 8;
  static_assert(kBM * kLdy <= 2 * kBM * kLdk, "");
  _Float16 *stage = &As[0][0][0];
#pragma unroll
  for (int j = 0; j < kWnv; ++j) {
    const int lc = waveN * kWnv * 16 + j * 16 + lane16;
    const float bv = (float)bias[n0 + lc], bg = (float)bias[H + n0 + lc];
#pragma unroll
    for (int i = 0; i < kWm; ++i)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int lr = waveM * kWm * 16 + i * 16 + hipdnn_wmma_acc_row(pair, e);
        const float v = acc[i][j][e] + bv;
        const float g = acc[i][kWnv + j][e] + bg;
        stage[lr * kLdy + lc] = (_Float16)(v * geluErf(g));
      }
  }
  HIPDNN_LDS_BARRIER();
  constexpr int kChunksPerRow = kBNV / 8;
  static_assert(kBM * kChunksPerRow % kThreads == 0, "");
#pragma unroll
  for (int q0 = 0; q0 < kBM * kChunksPerRow; q0 += kThreads) {
    const int q = q0 + tid, r = q / kChunksPerRow;
    const int c = (q % kChunksPerRow) * 8;
    const u32x4 v = *reinterpret_cast<const u32x4 *>(stage + r * kLdy + c);
    if (m0 + r < M)
      *reinterpret_cast<u32x4 *>(Y + (size_t)(m0 + r) * H + n0 + c) = v;
  }
#else
  (void)X;
  (void)W;
  (void)bias;
  (void)Y;
  (void)M;
  (void)K;
  (void)H;
#endif
}

// The kernel has a body only for the gfx11 WMMA encoding (gfx1170 reports a
// gfx11 name but implements the gfx12 one). It has been measured against
// the unfused GEMM + GEGLU on the gfx115x APUs only, so other gfx11 parts keep
// the pair. gcnArchName may carry feature suffixes ("gfx1151:xnack-").
bool fusedDevice() {
  constexpr int kMaxCachedDevices = 16;
  // 0 == not probed yet, 1 == no, 2 == yes.
  static int cached[kMaxCachedDevices] = {};
  auto probe = [](int d) {
    hipDeviceProp_t p;
    if (hipGetDeviceProperties(&p, d) != hipSuccess)
      return false;
    return std::strncmp(p.gcnArchName, "gfx115", 6) == 0;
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

extern "C" int hip_gemm_geglu_f16(void *stream, const void *input,
                                  const void *weight, const void *bias,
                                  void *output, int64_t M, int64_t K,
                                  int64_t H) {
  // Below one full row tile the unfused GEMM + GEGLU is faster (half the tile
  // idle and too few workgroups to fill the device).
  if (M < kBM || K <= 0 || H <= 0 || K % kBK != 0 || H % kBNV != 0 ||
      M > INT_MAX || K > INT_MAX || 2 * H > INT_MAX)
    return -1;
  const int64_t blocks = ((M + kBM - 1) / kBM) * (H / kBNV);
  if (blocks > INT_MAX)
    return -1;
  if (!input || !weight || !bias || !output || !aligned16(input) ||
      !aligned16(weight) || !aligned16(output))
    return -1;
  if (!fusedDevice())
    return -1;
  hipStream_t s = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  hipLaunchKernelGGL(gemmGegluKernel, dim3(static_cast<unsigned>(blocks)),
                     dim3(kThreads), 0, s,
                     static_cast<const _Float16 *>(input),
                     static_cast<const _Float16 *>(weight),
                     static_cast<const _Float16 *>(bias),
                     static_cast<_Float16 *>(output), static_cast<int>(M),
                     static_cast<int>(K), static_cast<int>(H));
  return static_cast<int>(hipGetLastError());
}
