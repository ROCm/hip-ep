/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
//===- winograd_conv_f32.hip - fp32 Winograd F(2x2, 3x3) conv instances ---===//
//
// One fused kernel: input transform V = B^T d B, the 16 products D = U V (one
// matrix product per position of the 4x4 transform), output transform
// A^T D A, bias, activation and residual. fp32 has no WMMA, so the products
// are fp32 multiply-adds that the compiler pairs (dual issue).
//
// A group is 8 waves of 32 lanes. A wave owns 2 of the 16 positions; the 16
// lanes of a position split the group's K rows and tiles into blocks of
// 16 K rows x 8 tiles, so a lane keeps 128 accumulators in registers. Every
// lane needs filter and input values that other lanes loaded, so both go
// through LDS:
//
//   for every 4 channels: each lane stores its part of U (a straight copy from
//   the filter store) and, when due, the transform of one 4x4 input patch;
//   barrier; each lane reads the U rows and V columns of its block and
//   accumulates; barrier.
//
// The loads for the next step are issued before the products, so that memory
// latency hides behind them. After the last channel the lanes exchange their
// sums through LDS, since the output transform of one (K row, tile) needs all
// 16 positions.
//
// LDS layout: neighbouring lanes must hit different banks. A block of 128-bit
// values that one lane owns has the stride of a whole row of lanes, not the
// other way round: with contiguous blocks every lane of a wave reads the same
// bank, at less than half the speed.
//
//===----------------------------------------------------------------------===//

#include <hip/hip_runtime.h>

#include <cstdint>

#include "winograd_conv_f32.h"

namespace {

typedef float Float2 __attribute__((ext_vector_type(2)));
typedef float Float4 __attribute__((ext_vector_type(4)));
// Loads and stores of tensor rows are aligned to one float only.
typedef Float2 Float2U __attribute__((aligned(4)));
typedef Float4 Float4U __attribute__((aligned(4)));

constexpr int kGroupSize = 256;
constexpr int kLaneRows = HIP_WINOGRAD_F32_LANE_ROWS;
constexpr int kLaneTiles = HIP_WINOGRAD_F32_LANE_TILES;
constexpr int kStep = 4;       // channels per U refill
constexpr int kLdsHalf = 4096; // floats: V, then U; the two exchange buffers

// The V layout with 24 tiles. false: as with 32 and 64 tiles, 3 to 6 % faster
// on gfx1201, but 2 spilled VGPRs and one wave less per SIMD on gfx1151. true:
// the like halves of two positions side by side, 226 VGPRs there. Not timed on
// gfx11.
#ifndef HIP_WINOGRAD_F32_PAIR_V
#ifdef __GFX12__
#define HIP_WINOGRAD_F32_PAIR_V 0
#else
#define HIP_WINOGRAD_F32_PAIR_V 1
#endif
#endif
constexpr bool kPairV = HIP_WINOGRAD_F32_PAIR_V;

// A barrier that orders LDS only. The fences are needed: s_barrier alone does
// not keep the compiler from moving an LDS access across it.
__device__ __forceinline__ void ldsBarrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// max(s, s * alpha) for alpha <= 1: none (1), ReLU (0) or LeakyRelu. A NaN
// stays a NaN and ReLU of -inf is 0.
__device__ __forceinline__ Float2 activate(Float2 s, float alpha) {
  const float n0 = alpha == 0.0f ? 0.0f : alpha * s.x;
  const float n1 = alpha == 0.0f ? 0.0f : alpha * s.y;
  return {s.x < n0 ? n0 : s.x, s.y < n1 ? n1 : s.y};
}

// 32-bit byte offsets from a base that is the same for the whole group, so the
// address needs one VGPR.
__device__ __forceinline__ const char *bytes(const void *p) {
  return static_cast<const char *>(p);
}

template <int kRows, bool kResidual>
__device__ __forceinline__ void
winogradBody(const float *x, const float *store, const float *biases,
             const float *residual, float *y, int C, int H, int W, int K,
             float alpha, float scale, float alpha2, float *lds) {
  constexpr int kTiles = hip_winograd_f32_tiles(kRows);
  constexpr int kRowBlocks = kRows / kLaneRows;    // per position
  constexpr int kTileBlocks = kTiles / kLaneTiles; // per position
  // 80 K rows x 24 tiles use 15 of the 16 lanes of a position. The last lane
  // does the work of the first one again: same values, same places, no branch.
  constexpr int kLanesUsed = kRowBlocks * kTileBlocks;
  static_assert(kLanesUsed == 16 || kLanesUsed == 15, "lanes per position");
  // One input patch per lane fills V for this many channels (whole refills of
  // U). Lanes that are left over fill the first channels again.
  constexpr int kVChannels = kGroupSize / kTiles / kStep * kStep;
  constexpr int kStepsPerV = kVChannels / kStep;
  constexpr int kRowVecs = kLaneRows / 4;
  // The 128-bit values of U that a lane copies per step.
  constexpr int kUVecs = kRowVecs * kRowBlocks / 4;
  constexpr int kVFloats = kVChannels * 16 * kTiles;
  constexpr int kUFloats = kUVecs * kGroupSize * 4;
  static_assert(kVFloats + kUFloats <= 2 * kLdsHalf, "V and U fit in LDS");

  float *V = lds;
  Float4 *U = reinterpret_cast<Float4 *>(lds + kVFloats);

  const int lane = __builtin_amdgcn_workitem_id_x();
  const int group = __builtin_amdgcn_workgroup_id_x();
  const int pos = lane >> 4;
  const int laneInPos = (lane & 15) < kLanesUsed ? lane & 15 : 0;
  const int rowBlock = laneInPos / kTileBlocks;
  const int tileBlock = laneInPos % kTileBlocks;
  const int tile = lane % kTiles;
  const int part = lane / kTiles;
  const int channel = part % kVChannels;
  // One (K row, tile) per lane and exchange round.
  const bool stores = kLanesUsed == 16 || lane < 16 * kLanesUsed;

  // Groups: the K blocks are the inner index, the tiles are a flat list along
  // the image rows. Going down the image instead is up to 15x slower when the
  // row length is a multiple of a large power of two.
  const int tilesW = W / 2;
  const int blocksK = (K + kRows - 1) / kRows;
  const int kBlock = group % blocksK, tBlock = group / blocksK;
  const unsigned flat = tBlock * kTiles + tile;
  const int ty = flat / static_cast<unsigned>(tilesW);
  const int tx = flat - ty * tilesW;
  const bool inImage = flat < static_cast<unsigned>(tilesW * (H / 2));

  // The lane's 4x4 input patch, rows 2 ty - 1 ... 2 ty + 2. A row is one
  // 128-bit load that is moved inside the image at the left and right edge
  // (`shift` columns); values outside the image are replaced by 0, not
  // multiplied, so a NaN next to the edge cannot leak in.
  const int x0 = inImage ? 2 * tx - 1 : 0;
  const int xLoad = min(max(x0, 0), W - 4);
  const int shift = x0 - xLoad;
  unsigned rowBytes[4];
  bool rowInImage[4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const int row = 2 * ty - 1 + r;
    rowInImage[r] = inImage && row >= 0 && row < H;
    rowBytes[r] = ((channel * H + (rowInImage[r] ? row : 0)) * W + xLoad) * 4u;
  }

  const Float4 *groupStore = reinterpret_cast<const Float4 *>(store) +
                             static_cast<int64_t>(kBlock) * C * (4 * kRows);
  const int steps = C / kStep, plane = H * W;
  Float4 nextU[kUVecs], nextRows[4];
  auto loadU = [&](int step) {
    const char *base =
        bytes(groupStore + static_cast<int64_t>(step) * (kUVecs * kGroupSize));
#pragma unroll
    for (int i = 0; i < kUVecs; ++i)
      nextU[i] = *reinterpret_cast<const Float4 *>(
          base + static_cast<unsigned>((i * kGroupSize + lane) * 16));
  };
  auto loadRows = [&](int chunk) {
    const char *base =
        bytes(x + static_cast<int64_t>(chunk) * kVChannels * plane);
#pragma unroll
    for (int r = 0; r < 4; ++r)
      nextRows[r] = *reinterpret_cast<const Float4U *>(base + rowBytes[r]);
  };

  float acc[kLaneRows][kLaneTiles];
#pragma unroll
  for (int k = 0; k < kLaneRows; ++k)
#pragma unroll
    for (int t = 0; t < kLaneTiles; ++t)
      acc[k][t] = 0.0f;

  // The V slot of a tile: (tile column in its block of 8, tile block) are the
  // low bits; bit 2 of the tile index is xor-ed with the position, so that
  // both the storing wave (one channel, 32 tiles) and the loading wave (two
  // positions) spread over the banks.
  const int tileHalf = (tile >> 2) & 1;
  const int tileSlot = (tile >> 3) * 4 + (tile & 3);
  auto halfOffset = [](int half, int p) {
    return (half ^ (p & 1)) * (kTiles / 2);
  };
  // Half the V values of a position.
  auto vHalf = [&](int half, int p) {
    return kPairV && kLanesUsed == 15
               ? ((p >> 1) * 4 + half * 2 + (p & 1)) * (kTiles / 2)
               : p * kTiles + halfOffset(half, p);
  };
  const Float4 *laneU = U + pos * kRowBlocks + rowBlock;

  loadU(0);
  loadRows(0);
  const int chunks = C / kVChannels;
  for (int chunk = 0; chunk < chunks; ++chunk) {
#pragma unroll
    for (int s = 0; s < kStepsPerV; ++s) {
#pragma unroll
      for (int i = 0; i < kUVecs; ++i)
        U[i * kGroupSize + lane] = nextU[i];
      if (s == 0) {
        // V = B^T d B, B^T = [1 0 -1 0; 0 1 1 0; 0 -1 1 0; 0 1 0 -1].
        float a[4][4], v[4][4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const Float4 q = nextRows[r];
          const bool in = rowInImage[r], left = shift < 0, right = shift > 0;
          const float d0 = in && !left ? (right ? q.y : q.x) : 0.0f;
          const float d1 = in ? (left ? q.x : right ? q.z : q.y) : 0.0f;
          const float d2 = in ? (left ? q.y : right ? q.w : q.z) : 0.0f;
          const float d3 = in && !right ? (left ? q.z : q.w) : 0.0f;
          a[r][0] = d0 - d2;
          a[r][1] = d1 + d2;
          a[r][2] = d2 - d1;
          a[r][3] = d1 - d3;
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          v[0][c] = a[0][c] - a[2][c];
          v[1][c] = a[1][c] + a[2][c];
          v[2][c] = a[2][c] - a[1][c];
          v[3][c] = a[1][c] - a[3][c];
        }
#pragma unroll
        for (int p = 0; p < 16; ++p)
          V[channel * 16 * kTiles + vHalf(tileHalf, p) + tileSlot] =
              v[p >> 2][p & 3];
      }
      const int step = chunk * kStepsPerV + s;
      loadU(min(step + 1, steps - 1));
      if (s == kStepsPerV - 1)
        loadRows(min(chunk + 1, chunks - 1));
      ldsBarrier();
#pragma unroll
      for (int c = 0; c < kStep; ++c) {
        float u[kLaneRows], v[kLaneTiles];
#pragma unroll
        for (int i = 0; i < kRowVecs; ++i) {
          const Float4 q = laneU[(c * kRowVecs + i) * 16 * kRowBlocks];
          u[4 * i] = q.x;
          u[4 * i + 1] = q.y;
          u[4 * i + 2] = q.z;
          u[4 * i + 3] = q.w;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const Float4 q = *reinterpret_cast<const Float4 *>(
              &V[(s * kStep + c) * 16 * kTiles + vHalf(i, pos) +
                 tileBlock * 4]);
          v[4 * i] = q.x;
          v[4 * i + 1] = q.y;
          v[4 * i + 2] = q.z;
          v[4 * i + 3] = q.w;
        }
        // Along the diagonals: two consecutive multiply-adds share no operand,
        // so the compiler can pair them.
#pragma unroll
        for (int d = 0; d < kLaneTiles; ++d)
#pragma unroll
          for (int k = 0; k < kLaneRows; ++k) {
            const int t = (k + d) % kLaneTiles;
            acc[k][t] = __builtin_fmaf(u[k], v[t], acc[k][t]);
          }
      }
      ldsBarrier();
    }
  }

  // Exchange. In round r every lane stores its sums of the local K rows 2r and
  // 2r + 1 and reads the 16 positions of one (K row, tile). There are two
  // buffers: round r + 1 is stored while round r is read.
  auto storeRound = [&](int r) {
    float *buffer = lds + (r & 1) * kLdsHalf;
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float *q = acc[2 * r + k] + 4 * i;
        *reinterpret_cast<Float4 *>(
            &buffer[pos * 256 + (k * kRowBlocks + rowBlock) * kTiles +
                    halfOffset(i, pos) + tileBlock * 4]) =
            Float4{q[0], q[1], q[2], q[3]};
      }
  };
  const int slot = ((part & 1) * kRowBlocks + (part >> 1)) * kTiles + tileSlot;
  const unsigned pixelBytes = (2 * ty * W + 2 * tx) * 4u;
  storeRound(0);
  ldsBarrier();
#pragma unroll
  for (int r = 0; r < kLaneRows / 2; ++r) {
    const float *buffer = lds + (r & 1) * kLdsHalf;
    float D[4][4], a[2][4];
#pragma unroll
    for (int p = 0; p < 16; ++p)
      D[p >> 2][p & 3] = buffer[p * 256 + slot + halfOffset(tileHalf, p)];
    if (r + 1 < kLaneRows / 2) {
      storeRound(r + 1);
      ldsBarrier();
    }
    const int k = kBlock * kRows + (part >> 1) * kLaneRows + 2 * r + (part & 1);
    if (stores && inImage && k < K) {
      // A^T D A, A^T = [1 1 1 0; 0 1 -1 -1].
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        a[0][c] = D[0][c] + D[1][c] + D[2][c];
        a[1][c] = D[1][c] - D[2][c] - D[3][c];
      }
      // Without a bias add -0, which keeps every value, also -0.
      const float bias = biases ? biases[k] : -0.0f;
      const size_t planeStart = static_cast<size_t>(k) * plane;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        Float2 t = {a[i][0] + a[i][1] + a[i][2] + bias,
                    a[i][1] - a[i][2] - a[i][3] + bias};
        const unsigned at = pixelBytes + i * W * 4u;
        t = activate(t, alpha);
        if (kResidual)
          t = activate(t * scale + *reinterpret_cast<const Float2U *>(
                                       bytes(residual + planeStart) + at),
                       alpha2);
        *reinterpret_cast<Float2U *>(
            reinterpret_cast<char *>(y + planeStart) + at) = t;
      }
    }
  }
}

template <int kRows, bool kResidual>
__global__ __attribute__((amdgpu_flat_work_group_size(kGroupSize, kGroupSize)))
void winograd_f23_conv_f32_kernel(const float *x, const float *store,
                                  const float *bias, const float *residual,
                                  float *y, int C, int H, int W, int K,
                                  float alpha, float scale, float alpha2) {
  __shared__ __align__(16) float lds[2 * kLdsHalf];
  winogradBody<kRows, kResidual>(x, store, bias, residual, y, C, H, W, K, alpha,
                                 scale, alpha2, lds);
}

template <int kRows, bool kResidual> int launch(const HipWinogradF32Args &a) {
  const int64_t groups = hip_winograd_f32_round_up(a.k, kRows) / kRows *
                         hip_winograd_f32_tile_groups(kRows, a.h, a.w);
  // The grid is counted in work items with 32 bits.
  if (groups * kGroupSize > INT64_C(0xffffffff))
    return -3;
  (void)hipGetLastError();
  hipLaunchKernelGGL((winograd_f23_conv_f32_kernel<kRows, kResidual>),
                     dim3(static_cast<unsigned>(groups)), dim3(kGroupSize), 0,
                     static_cast<hipStream_t>(a.stream), a.x, a.store, a.bias,
                     a.residual, a.y, a.c, a.h, a.w, a.k, a.alpha, a.scale,
                     a.alpha2);
  return hipGetLastError();
}

} // namespace

int hip_winograd_f32_launch(const HipWinogradF32Args &a) {
  if (a.kRows == 64)
    return a.residual ? launch<64, true>(a) : launch<64, false>(a);
  if (a.kRows == 32)
    return a.residual ? launch<32, true>(a) : launch<32, false>(a);
  if (a.kRows == 80)
    return a.residual ? launch<80, true>(a) : launch<80, false>(a);
  return -2;
}
