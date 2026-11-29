/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===----------------------------------------------------------------------===//
// Fused FA-2 WMMA prefill kernel for com.microsoft.MultiHeadAttention.
//
// Replaces the decomposed hipBLASLt pipeline (Q/K/V transpose -> score GEMM ->
// softmax -> value GEMM -> O transpose) that materializes the full fp32 score
// matrix S[B,N,Sq,Skv] in global memory. For the Qwen VLM vision encoder
// (B=1, N=16, Sq=Skv=7296, H=72) that matrix is ~3.4 GB and the op is entirely
// HBM-bandwidth bound (~2.9 s / prefill). Flash-attention keeps the running
// (m, l, O) softmax state in registers and never writes S to DRAM.
//
// This is the non-causal (bidirectional), self-attention (N_q == N_kv, HpG==1)
// specialization modeled on the GQA flash-prefill v7 kernel (gqa_kernel.hip):
//   * Q resident in registers as 16x16 WMMA fragments (D-tiled).
//   * K streamed from global straight into WMMA fragments.
//   * V staged into LDS; P (probabilities) transposed through LDS.
//   * Score / value GEMMs run on the RDNA3.5 WMMA matrix unit (wave32).
//   * Intra-wave online softmax in log2e space.
//
// Head dim H need not be a multiple of 16: the kernel is templated on the
// padded D (next multiple of 16) and the tail D-tile is masked-loaded (valid
// columns real, padded columns zero) so the padded dims contribute 0 to the
// QK dot and produce discarded (unwritten) output columns.
//
// Layout (matches the runtime call site after the K/V transpose):
//   Q      : [B, Sq,  N, H]   fp16   (BSND == BSHD, no transpose needed)
//   Kcache : [B, N, max_seq, H]  fp16   (BNSD, transposed from BSND)
//   Vcache : [B, N, max_seq, H]  fp16   (BNSD)
//   O      : [B, Sq,  N, H]   fp16   (BSND, no transpose needed)
//===----------------------------------------------------------------------===//

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "hip_arch_compat.h"
#include "hip_custom_kernels.h"

namespace {

constexpr int kWmmaTile = 16;  // RDNA3 WMMA 16x16x16 tile
constexpr float kLog2e = 1.4426950408889634f;

// half16_t holds one WMMA A/B fragment; its width tracks HIPDNN_WMMA_FRAG_ELEMS
// (16 on gfx11, 8 on the gfx12-style encoding gfx1170/gfx12xx use). half16_raw_t
// stays a fixed 16 for the plain D-tile copies that stage V into LDS -- those
// are not fragments and must move a whole tile regardless of encoding.
typedef _Float16 half16_t __attribute__((ext_vector_type(HIPDNN_WMMA_FRAG_ELEMS)));
typedef _Float16 half16_raw_t __attribute__((ext_vector_type(16)));
typedef _Float16 half8_t __attribute__((ext_vector_type(8)));
typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef _Float16 half4_t __attribute__((ext_vector_type(4)));
typedef float float8_t __attribute__((ext_vector_type(8)));

#define MHA_FRAG_LOAD(ptr) (*reinterpret_cast<const half16_t *>(ptr))
#define MHA_HALF16_LOAD(ptr) (*reinterpret_cast<const half16_raw_t *>(ptr))

// Trap only where NEITHER encoding exists (e.g. CDNA/wave64). Keying on the
// gfx11 spelling alone made every WMMA site here a __builtin_trap() on gfx1170.
#if !HIPDNN_HAS_WMMA
static __device__ __forceinline__ float8_t
mha_wmma_unavailable(half16_t, half16_t, float8_t c) {
  __builtin_trap();
  return c;
}
#undef HIPDNN_WMMA_F32_16X16X16_F16
#define HIPDNN_WMMA_F32_16X16X16_F16(a, b, c) mha_wmma_unavailable((a), (b), (c))
#endif

// Load a whole 16-wide D-tile of a contiguous head-dim row, zero-padding
// columns >= d. Used to stage V into LDS, where a full tile is always needed.
// The common case is a single vectorized 128-bit load; only the tail tile of a
// non-multiple-of-16 head dim takes the masked path.
__device__ __forceinline__ half16_raw_t mha_load_dtile(const _Float16 *row,
                                                       int dt, int d) {
  if ((dt + 1) * kWmmaTile <= d)
    return MHA_HALF16_LOAD(row + dt * kWmmaTile);
  half16_raw_t r{};
#pragma unroll
  for (int e = 0; e < kWmmaTile; ++e) {
    const int c = dt * kWmmaTile + e;
    r[e] = (c < d) ? row[c] : (_Float16)0.0f;
  }
  return r;
}

// Load this lane's WMMA A/B fragment from a D-tile: HIPDNN_WMMA_FRAG_ELEMS
// halves starting at dt*16 + k_off, where k_off is 0 on gfx11 (each lane takes
// the full 16-wide K range) and pair*8 on the gfx12-style encoding (each lane
// takes only its half of K).
__device__ __forceinline__ half16_t mha_load_frag(const _Float16 *row, int dt,
                                                  int k_off, int d) {
  const int base = dt * kWmmaTile + k_off;
  if (base + HIPDNN_WMMA_FRAG_ELEMS <= d)
    return MHA_FRAG_LOAD(row + base);
  half16_t r{};
#pragma unroll
  for (int e = 0; e < HIPDNN_WMMA_FRAG_ELEMS; ++e)
    r[e] = (base + e < d) ? row[base + e] : (_Float16)0.0f;
  return r;
}

// ---------------------------------------------------------------------------
// Non-causal FA-2 WMMA prefill (HpG == 1). Grid: (num_q_tiles * B, N).
// Block: NW*32 threads. Each wave owns MT 16-row query sub-tiles; the K/V tile
// is shared block-wide (V in LDS, K streamed from global), and each K/V
// fragment feeds all MT M-tiles so LDS/global K/V traffic is amortized MT x.
// ---------------------------------------------------------------------------
// The softmax state (Q fragments, O accumulators, per-row m/l) must stay
// register-resident; an explicit occupancy target stops the backend from buying
// extra waves with scratch traffic. The bound tracks register demand, which
// grows with the D_PAD / kWmmaTile tile count.
//
// SEG adds a segment mask: query q attends to key k only when q_seg[q] ==
// k_seg[k] (the per-frame mask of Qwen-VL style vision encoders). The block's
// query segments sit in LDS, and the instance targets one wave fewer: at the
// unmasked bound the extra id registers spill (gfx11-generic, d72 vision
// attention measured 23.2 ms spilling vs 20.4 ms at the lower bound). A row
// can see whole KV tiles with no key it may attend to, so its running max
// stays -inf across them; the exponent base is clamped for those rows instead
// of evaluating exp2(-inf - -inf).
template <int NW, int BKV, int D_PAD, int MT, bool SEG>
__global__ void __launch_bounds__(NW * 32)
__attribute__((amdgpu_waves_per_eu((D_PAD <= 32 ? 9 : (D_PAD <= 48 ? 7 : 6)) -
                                   (SEG ? 1 : 0))))
mha_flash_prefill_kernel(
    const _Float16 *__restrict__ Q,       // [B, sq, N, d]
    const _Float16 *__restrict__ Kcache,  // [B, N, max_seq, d]
    const _Float16 *__restrict__ Vcache,  // [B, N, max_seq, d]
    _Float16 *__restrict__ O,             // [B, sq, N, d]
    int N, int sq, int skv, int d, int max_seq, float scale,
    const int64_t *__restrict__ q_seg,    // [sq], SEG only
    const int64_t *__restrict__ k_seg) {  // [skv], SEG only
  constexpr int ROWS = NW * MT * kWmmaTile;   // query rows per block
  constexpr int S_TILES_J = BKV / kWmmaTile;  // key-tiles per KV block
  constexpr int D_TILES = D_PAD / kWmmaTile;  // padded head-dim tiles
  constexpr int P_STR = BKV + 2;              // P_lds row stride (bank pad)
  constexpr int KV_STR = D_PAD + 2;           // V_lds row stride (bank pad)

  const int num_q_tiles = (sq + ROWS - 1) / ROWS;
  const int q_tile_idx = __builtin_amdgcn_readfirstlane(blockIdx.x % num_q_tiles);
  const int batch = __builtin_amdgcn_readfirstlane(blockIdx.x / num_q_tiles);
  const int head = __builtin_amdgcn_readfirstlane(blockIdx.y);  // HpG==1

  const int tid = threadIdx.x;
  const int wave_id = tid / 32;
  const int lane_id = tid % 32;
  const int wmma_lane = lane_id % kWmmaTile;
  const int pair = lane_id / kWmmaTile;  // selects this lane's accumulator rows
  // K-axis base this lane's pair-half contributes to every A/B fragment: 0 on
  // gfx11 (lanes 0-15 and 16-31 hold identical data), pair*8 on the gfx12-style
  // encoding (K split across the lane halves, no replication).
  const int k_off = hipdnn_wmma_k_off(pair);

  const int q_start = q_tile_idx * ROWS;
  const int row_base = q_start + wave_id * MT * kWmmaTile;  // wave's first row
  const int pbase = wave_id * MT * kWmmaTile;               // wave's P_lds base

  extern __shared__ char smem_mha[];
  _Float16 *V_lds = reinterpret_cast<_Float16 *>(smem_mha);
  _Float16 *P_lds =
      reinterpret_cast<_Float16 *>(smem_mha + (size_t)BKV * KV_STR * sizeof(_Float16));

  // KV base for this (batch, head): Kcache/Vcache are BNSD.
  const size_t kv_base =
      ((size_t)batch * N + head) * (size_t)max_seq * (size_t)d;

  // ---- Q resident in registers: Q_reg[mt][tk], row = row_base+mt*16+wmma_lane
  half16_t Q_reg[MT][D_TILES];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int q_pos = row_base + mt * kWmmaTile + wmma_lane;
    const bool valid = q_pos < sq;
    const size_t q_row =
        ((size_t)(batch * sq + (valid ? q_pos : 0)) * N + head) * (size_t)d;
#pragma unroll
    for (int tk = 0; tk < D_TILES; ++tk)
      Q_reg[mt][tk] =
          valid ? mha_load_frag(&Q[q_row], tk, k_off, d) : half16_t{};
  }

  // ---- running softmax state; O carried compactly as fp16 ----
  half8_t O_h[MT][D_TILES] = {};
  float m_reg[MT][8];
  float l_reg[MT][8];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      m_reg[mt][e] = -INFINITY;
      l_reg[mt][e] = 0.0f;
    }

  // Segment of each of the block's query rows, after P_lds (SEG only).
  [[maybe_unused]] int64_t *seg_lds = reinterpret_cast<int64_t *>(
      smem_mha + (size_t)BKV * KV_STR * sizeof(_Float16) +
      (size_t)ROWS * P_STR * sizeof(_Float16));
  if constexpr (SEG) {
    for (int i = tid; i < ROWS; i += NW * 32) {
      const int q_pos = q_start + i;
      seg_lds[i] = q_seg[q_pos < sq ? q_pos : 0];
    }
    __syncthreads();
  }

  // Non-causal: every query attends to all keys [0, skv), or to the keys of
  // its own segment under SEG.
  const int num_tiles = (skv + BKV - 1) / BKV;

  for (int t = 0; t < num_tiles; ++t) {
    const int kv0 = t * BKV;

    // ---- cooperative V staging into LDS (K streams from global) ----
    for (int i = tid; i < BKV * D_TILES; i += NW * 32) {
      const int kv_local = i / D_TILES;
      const int dt = i % D_TILES;
      const int kv_pos = kv0 + kv_local;
      const bool kvalid = kv_pos < skv;
      half16_raw_t vv =
          kvalid ? mha_load_dtile(&Vcache[kv_base + (size_t)kv_pos * d], dt, d)
                 : half16_raw_t{};
      *reinterpret_cast<half16_raw_t *>(
          &V_lds[kv_local * KV_STR + dt * kWmmaTile]) = vv;
    }

    // ---- score GEMM: K streamed from global, reused across MT M-tiles ----
    float8_t S_reg[MT][S_TILES_J];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int sj = 0; sj < S_TILES_J; ++sj) S_reg[mt][sj] = float8_t{};

#pragma unroll
    for (int sj = 0; sj < S_TILES_J; ++sj) {
      const int key = kv0 + sj * kWmmaTile + wmma_lane;
      const bool kvalid = key < skv;
      const _Float16 *k_row = &Kcache[kv_base + (size_t)(kvalid ? key : 0) * d];
#pragma unroll  // static tk keeps Q_reg[][] register-resident
      for (int tk = 0; tk < D_TILES; ++tk) {
        half16_t k_frag =
            kvalid ? mha_load_frag(k_row, tk, k_off, d) : half16_t{};
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
          S_reg[mt][sj] = HIPDNN_WMMA_F32_16X16X16_F16(
              Q_reg[mt][tk], k_frag, S_reg[mt][sj]);
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int sj = 0; sj < S_TILES_J; ++sj)
#pragma unroll
        for (int e = 0; e < 8; ++e) S_reg[mt][sj][e] *= scale * kLog2e;

    // Segment of each key column this lane holds (SEG only).
    [[maybe_unused]] int64_t key_seg[S_TILES_J];
    if constexpr (SEG) {
#pragma unroll
      for (int sj = 0; sj < S_TILES_J; ++sj) {
        const int kv_pos = kv0 + sj * kWmmaTile + wmma_lane;
        key_seg[sj] = k_seg[kv_pos < skv ? kv_pos : 0];
      }
    }

    // ---- online softmax (per M-tile, intra-wave); fold corr into O_h ----
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      float corr_e[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        float rmax = -INFINITY;
#pragma unroll
        for (int sj = 0; sj < S_TILES_J; ++sj) {
          const int kv_pos = kv0 + sj * kWmmaTile + wmma_lane;
          bool masked = kv_pos >= skv;
          if constexpr (SEG)
            masked = masked || key_seg[sj] != seg_lds[pbase + mt * kWmmaTile +
                                                      hipdnn_wmma_acc_row(pair, e)];
          if (masked) S_reg[mt][sj][e] = -INFINITY;
          rmax = fmaxf(rmax, S_reg[mt][sj][e]);
        }
        rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
        rmax = fmaxf(rmax, __shfl_xor(rmax, 4));
        rmax = fmaxf(rmax, __shfl_xor(rmax, 8));

        const float m_old = m_reg[mt][e];
        const float m_new = fmaxf(m_old, rmax);
        // A row with no attendable key yet keeps m = -inf; base its
        // exponents at 0 so corr and p come out 0 rather than NaN.
        const float m_base = (SEG && m_new == -INFINITY) ? 0.0f : m_new;
        const float corr = exp2f(m_old - m_base);
        corr_e[e] = corr;

        const int row = hipdnn_wmma_acc_row(pair, e);
        float rsum = 0.0f;
#pragma unroll
        for (int sj = 0; sj < S_TILES_J; ++sj) {
          const float p = exp2f(S_reg[mt][sj][e] - m_base);
          rsum += p;
          P_lds[(pbase + mt * kWmmaTile + row) * P_STR + sj * kWmmaTile +
                wmma_lane] = static_cast<_Float16>(p);
        }
        rsum += __shfl_xor(rsum, 1);
        rsum += __shfl_xor(rsum, 2);
        rsum += __shfl_xor(rsum, 4);
        rsum += __shfl_xor(rsum, 8);

        m_reg[mt][e] = m_new;
        l_reg[mt][e] = corr * l_reg[mt][e] + rsum;
      }
#pragma unroll
      for (int tj = 0; tj < D_TILES; ++tj)
#pragma unroll
        for (int e = 0; e < 8; ++e)
          O_h[mt][tj][e] =
              static_cast<_Float16>((float)O_h[mt][tj][e] * corr_e[e]);
    }
    __syncthreads();  // P_lds produced; V_lds staged -> both read below

    // ---- value GEMM: V gathered once per (tj,tk), reused across MT ----
#pragma unroll  // static tj keeps O_h[][] register-resident
    for (int tj = 0; tj < D_TILES; ++tj) {
      float8_t Of[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int e = 0; e < 8; ++e) Of[mt][e] = (float)O_h[mt][tj][e];
#pragma unroll
      for (int tk = 0; tk < S_TILES_J; ++tk) {
        half16_t v_frag;
#pragma unroll
        for (int e = 0; e < HIPDNN_WMMA_FRAG_ELEMS; ++e)
          v_frag[e] = V_lds[(tk * kWmmaTile + k_off + e) * KV_STR +
                            tj * kWmmaTile + wmma_lane];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          half16_t p_frag = MHA_FRAG_LOAD(
              &P_lds[(pbase + mt * kWmmaTile + wmma_lane) * P_STR +
                     tk * kWmmaTile + k_off]);
          Of[mt] = HIPDNN_WMMA_F32_16X16X16_F16(p_frag, v_frag, Of[mt]);
        }
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int e = 0; e < 8; ++e)
          O_h[mt][tj][e] = static_cast<_Float16>(Of[mt][e]);
    }
    __syncthreads();  // WAR: V_lds reused next tile
  }

  // ---- Epilogue: O / l, write only valid head-dim columns ----
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int tj = 0; tj < D_TILES; ++tj)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row = hipdnn_wmma_acc_row(pair, e);
        const int c = tj * kWmmaTile + wmma_lane;
        const int q_pos = row_base + mt * kWmmaTile + row;
        if (q_pos < sq && c < d) {
          const float l_val = fmaxf(l_reg[mt][e], 1e-6f);
          const float out_val = (float)O_h[mt][tj][e] / l_val;
          O[((size_t)(batch * sq + q_pos) * N + head) * d + c] =
              static_cast<_Float16>(out_val);
        }
      }
}

// ---------------------------------------------------------------------------
// Transposed FA-2 WMMA prefill: S^T = K Q^T and O^T = V^T P^T.
//
// With the query as the WMMA column, each lane owns one query and the
// accumulator rows are keys (scores) or head dims (output). The row max is
// then an in-lane reduction plus one exchange with the partner lane (lane ^
// 16, which holds the other keys of the same query), m and l are scalars, and
// P feeds the value GEMM straight from registers as the B operand: on gfx11 a
// lane holds the even or the odd keys of a 16-key step and swaps half of them
// with its partner, on the gfx12-style encoding its accumulator rows already
// are its K half. V is staged into LDS transposed so its A fragments are
// contiguous. Same grid and block shape as mha_flash_prefill_kernel with MT 1;
// requires d % 8 == 0 (V rows staged in 8-half chunks).
//
// SEG: when every key of a KV tile has one segment, the tile is masked by a
// single compare per lane (the one-image vision case never compares per key).
// ---------------------------------------------------------------------------
template <int NW, int D_PAD, bool SEG, int WAVES>
__global__ void __launch_bounds__(NW * 32)
__attribute__((amdgpu_waves_per_eu(WAVES)))
mha_flash_prefill_t_kernel(const _Float16 *__restrict__ Q,
                           const _Float16 *__restrict__ Kcache,
                           const _Float16 *__restrict__ Vcache,
                           _Float16 *__restrict__ O, int N, int sq, int skv,
                           int d, int max_seq, float scale,
                           const int64_t *__restrict__ q_seg,
                           const int64_t *__restrict__ k_seg) {
  constexpr int BKV = 64;
  constexpr int ROWS = NW * kWmmaTile;
  constexpr int S_TILES = BKV / kWmmaTile;
  constexpr int D_TILES = D_PAD / kWmmaTile;
  constexpr int VT_STR = BKV + 8;    // halves; keeps every fragment 16B aligned
  constexpr int K_STR = D_PAD + 8;   // halves

  const int num_q_tiles = (sq + ROWS - 1) / ROWS;
  const int q_tile_idx = __builtin_amdgcn_readfirstlane(blockIdx.x % num_q_tiles);
  const int batch = __builtin_amdgcn_readfirstlane(blockIdx.x / num_q_tiles);
  const int head = __builtin_amdgcn_readfirstlane(blockIdx.y);

  const int tid = threadIdx.x;
  const int wave_id = tid / 32;
  const int lane_id = tid % 32;
  const int wmma_lane = lane_id % kWmmaTile;
  const int pair = lane_id / kWmmaTile;
  const int k_off = hipdnn_wmma_k_off(pair);

  extern __shared__ char smem_mha[];
  _Float16 *VT_lds = reinterpret_cast<_Float16 *>(smem_mha);
  _Float16 *K_lds = VT_lds + D_PAD * VT_STR;
  [[maybe_unused]] int64_t *kseg_lds = reinterpret_cast<int64_t *>(K_lds + BKV * K_STR);

  const size_t kv_base = ((size_t)batch * N + head) * (size_t)max_seq * (size_t)d;
  const int q_pos = q_tile_idx * ROWS + wave_id * kWmmaTile + wmma_lane;
  const bool q_valid = q_pos < sq;
  const size_t q_row =
      ((size_t)(batch * sq + (q_valid ? q_pos : 0)) * N + head) * (size_t)d;

  // Q as the B operand: column = this lane's query, K = head dim.
  half16_t Q_reg[D_TILES];
#pragma unroll
  for (int tk = 0; tk < D_TILES; ++tk)
    Q_reg[tk] = q_valid ? mha_load_frag(&Q[q_row], tk, k_off, d) : half16_t{};
  [[maybe_unused]] int64_t q_seg_v = 0;
  if constexpr (SEG) q_seg_v = q_seg[q_valid ? q_pos : 0];

  float8_t O_acc[D_TILES] = {};
  float m_run = -INFINITY, l_run = 0.0f;
  const float qk_scale = scale * kLog2e;
  const int chunks_per_key = d / 8;

  // K / V staging in 8-half chunks of a key row. Without SEG they are read one
  // tile ahead into registers (vision d72: 9.4 vs 9.7 ms); with SEG those 28
  // VGPRs spill (10.6 vs 10.0 ms), so each tile is read at its own staging
  // step. Chunks past d stay zero, so K's padded head dims add nothing to the
  // scores. K chunk c is key c / (D_PAD / 8), head dims
  // (c % (D_PAD / 8)) * 8 ..; a V unit is the same 8 head dims of 4
  // consecutive keys, so the transpose into VT_lds is 8 8-byte stores (a
  // half-wave covers 128 contiguous bytes of one row) instead of 32 2-byte ones.
  constexpr int CHUNKS = BKV * (D_PAD / 8);
  constexpr int STAGE = (CHUNKS + NW * 32 - 1) / (NW * 32);
  constexpr int V_UNITS = (BKV / 4) * (D_PAD / 8);
  static_assert(V_UNITS <= NW * 32, "one V unit per thread");
  half8_t k_next[STAGE], v_next[4];
  auto load_tile = [&](int kv0) {
#pragma unroll
    for (int j = 0; j < STAGE; ++j) {
      const int c = tid + j * NW * 32;
      const int key = c / (D_PAD / 8);
      const int c8 = c - key * (D_PAD / 8);
      const int kv_pos = kv0 + key;
      k_next[j] = half8_t{};
      if (c < CHUNKS && kv_pos < skv && c8 < chunks_per_key)
        k_next[j] = *reinterpret_cast<const half8_t *>(
            &Kcache[kv_base + (size_t)kv_pos * d + c8 * 8]);
    }
    const int kg = tid % (BKV / 4);
    const int c8 = tid / (BKV / 4);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int kv_pos = kv0 + kg * 4 + r;
      v_next[r] = half8_t{};
      if (tid < V_UNITS && kv_pos < skv && c8 < chunks_per_key)
        v_next[r] = *reinterpret_cast<const half8_t *>(
            &Vcache[kv_base + (size_t)kv_pos * d + c8 * 8]);
    }
  };

  constexpr bool kPrefetch = !SEG && D_PAD == 80;  // d64 spills with it
  const int num_tiles = (skv + BKV - 1) / BKV;
  if constexpr (kPrefetch) load_tile(0);
  for (int t = 0; t < num_tiles; ++t) {
    const int kv0 = t * BKV;
    if constexpr (!kPrefetch) load_tile(kv0);

    // ---- stage this tile's K, V^T (and key segments) into LDS ----
#pragma unroll
    for (int j = 0; j < STAGE; ++j) {
      const int c = tid + j * NW * 32;
      if (c < CHUNKS) {
        const int key = c / (D_PAD / 8);
        const int c8 = c - key * (D_PAD / 8);
        *reinterpret_cast<half8_t *>(&K_lds[key * K_STR + c8 * 8]) = k_next[j];
      }
    }
    if (tid < V_UNITS) {
      const int kg = tid % (BKV / 4);
      const int c8 = tid / (BKV / 4);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const half4_t col = {v_next[0][i], v_next[1][i], v_next[2][i], v_next[3][i]};
        *reinterpret_cast<half4_t *>(&VT_lds[(c8 * 8 + i) * VT_STR + kg * 4]) = col;
      }
    }
    if constexpr (SEG) {
      for (int i = tid; i < BKV; i += NW * 32) {
        const int kv_pos = kv0 + i;
        kseg_lds[i] = k_seg[kv_pos < skv ? kv_pos : skv - 1];
      }
    }
    __syncthreads();  // K, V^T and key segments staged
    if constexpr (kPrefetch)
      if (t + 1 < num_tiles) load_tile(kv0 + BKV);

    [[maybe_unused]] bool tile_uniform = true;
    [[maybe_unused]] int64_t tile_seg = 0;
    if constexpr (SEG) {
      const uint64_t s0 = static_cast<uint64_t>(kseg_lds[0]);
      tile_seg = static_cast<int64_t>(
          (static_cast<uint64_t>(__builtin_amdgcn_readfirstlane(
               static_cast<uint32_t>(s0 >> 32))) << 32) |
          __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(s0)));
      tile_uniform = __all(kseg_lds[lane_id] == tile_seg &&
                           kseg_lds[lane_id + 32] == tile_seg);
      // A one-segment tile none of this wave's queries belongs to adds
      // nothing: skip its GEMMs and softmax (the barriers still run).
      if (tile_uniform && __all(q_seg_v != tile_seg)) {
        __syncthreads();
        continue;
      }
    }
    // Per-key masking only where a key can be masked: the last, partial tile,
    // or (SEG) a tile not wholly in every query's segment.
    bool need_mask = kv0 + BKV > skv;
    if constexpr (SEG) need_mask = need_mask || !tile_uniform || q_seg_v != tile_seg;
    need_mask = __any(need_mask);

    // ---- S^T = K Q^T: K from LDS as the A operand ----
    float8_t S[S_TILES];
#pragma unroll
    for (int sj = 0; sj < S_TILES; ++sj) {
      S[sj] = float8_t{};
      const _Float16 *k_row = &K_lds[(sj * kWmmaTile + wmma_lane) * K_STR + k_off];
#pragma unroll
      for (int tk = 0; tk < D_TILES; ++tk)
        S[sj] = HIPDNN_WMMA_F32_16X16X16_F16(MHA_FRAG_LOAD(k_row + tk * kWmmaTile),
                                             Q_reg[tk], S[sj]);
    }

    // ---- online softmax over this lane's 32 keys of its query ----
    float rmax = -INFINITY;
    if (need_mask) {
#pragma unroll
      for (int sj = 0; sj < S_TILES; ++sj)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int kl = sj * kWmmaTile + hipdnn_wmma_acc_row(pair, e);
          bool masked = kv0 + kl >= skv;
          if constexpr (SEG)
            masked = masked || (tile_uniform ? q_seg_v != tile_seg
                                             : q_seg_v != kseg_lds[kl]);
          const float s = masked ? -INFINITY : S[sj][e] * qk_scale;
          S[sj][e] = s;
          rmax = fmaxf(rmax, s);
        }
    } else {
#pragma unroll
      for (int sj = 0; sj < S_TILES; ++sj)
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          S[sj][e] *= qk_scale;
          rmax = fmaxf(rmax, S[sj][e]);
        }
    }
    rmax = fmaxf(rmax, __shfl_xor(rmax, 16));
    const float m_new = fmaxf(m_run, rmax);
    // A query with no attendable key yet keeps m = -inf; base its exponents
    // at 0 so corr and p come out 0 rather than NaN.
    const float m_base = (SEG && m_new == -INFINITY) ? 0.0f : m_new;
    const float corr = exp2f(m_run - m_base);
    float rsum = 0.0f;
#pragma unroll
    for (int sj = 0; sj < S_TILES; ++sj)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        S[sj][e] = exp2f(S[sj][e] - m_base);
        rsum += S[sj][e];
      }
    m_run = m_new;
    l_run = l_run * corr + rsum;  // this lane's keys; combined at the end
#pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt)
#pragma unroll
      for (int e = 0; e < 8; ++e) O_acc[dt][e] *= corr;

    // ---- O^T += V^T P^T: P from registers as the B operand ----
#pragma unroll
    for (int sj = 0; sj < S_TILES; ++sj) {
      half16_t p_frag;
#if HIPDNN_WMMA_GFX12
#pragma unroll
      for (int e = 0; e < 8; ++e) p_frag[e] = static_cast<_Float16>(S[sj][e]);
#else
      // Own half2 words hold keys (2e + pair) for e = 2i, 2i + 1; fragment
      // word e needs keys 2e and 2e + 1, i.e. element e of the pair-0 lane
      // (low half) and of the pair-1 lane (high half).
      uint32_t own[4], other[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const half2_t h = {static_cast<_Float16>(S[sj][2 * i]),
                           static_cast<_Float16>(S[sj][2 * i + 1])};
        own[i] = __builtin_bit_cast(uint32_t, h);
        other[i] = __builtin_amdgcn_permlanex16(own[i], own[i], 0x76543210u,
                                                0xfedcba98u, false, false);
      }
      uint32_t words[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const uint32_t lo = pair == 0 ? own[e >> 1] : other[e >> 1];
        const uint32_t hi = pair == 0 ? other[e >> 1] : own[e >> 1];
        words[e] = __builtin_amdgcn_perm(hi, lo, (e & 1) ? 0x07060302u : 0x05040100u);
      }
      p_frag = __builtin_bit_cast(half16_t, words);
#endif
#pragma unroll
      for (int dt = 0; dt < D_TILES; ++dt) {
        const half16_t v_frag = MHA_FRAG_LOAD(
            &VT_lds[(dt * kWmmaTile + wmma_lane) * VT_STR + sj * kWmmaTile + k_off]);
        O_acc[dt] = HIPDNN_WMMA_F32_16X16X16_F16(v_frag, p_frag, O_acc[dt]);
      }
    }
    __syncthreads();  // WAR: VT_lds / kseg_lds reused next tile
  }

  // ---- Epilogue: O^T rows are head dims of this lane's query ----
  const float l_tot = fmaxf(l_run + __shfl_xor(l_run, 16), 1e-6f);
  const float inv_l = 1.0f / l_tot;
  if (q_valid) {
    _Float16 *o_row = &O[((size_t)(batch * sq + q_pos) * N + head) * d];
#pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int c = dt * kWmmaTile + hipdnn_wmma_acc_row(pair, e);
        if (c < d) o_row[c] = static_cast<_Float16>(O_acc[dt][e] * inv_l);
      }
  }
}

static inline size_t mha_prefill_t_smem_bytes(int d_pad, bool seg) {
  return (size_t)d_pad * (64 + 8) * sizeof(_Float16) +
         (size_t)64 * (d_pad + 8) * sizeof(_Float16) +
         (seg ? 64 * sizeof(int64_t) : 0);
}

static inline size_t mha_prefill_smem_bytes(int nw, int bkv, int d_pad, int mt,
                                            bool seg = false) {
  const size_t v_lds = (size_t)bkv * (d_pad + 2) * sizeof(_Float16);
  const size_t p_lds = (size_t)(nw * mt * 16) * (bkv + 2) * sizeof(_Float16);
  const size_t seg_lds = seg ? (size_t)(nw * mt * 16) * sizeof(int64_t) : 0;
  return v_lds + p_lds + seg_lds;
}

// Default launch config (correctness-first; autotune can be layered later).
// rows/block = NW*MT*16 = 64; V+P LDS at d_pad=80,BKV=64 ~= 19 KB.
constexpr int kMhaNW = 4;
constexpr int kMhaBKV = 64;
constexpr int kMhaMT = 1;
// SEG blocks from d_pad 64 run 8 waves (128 rows): V staging is shared by
// twice the rows. gfx11-generic, 7292 x 16 x d72 vision attention: 18.1 ms vs
// 20.7 ms at 4 waves, 18.7 ms at 16. Narrower heads stay at 4 (d48 spills at 8).
constexpr int kMhaSegNW = 8;
constexpr int kMhaSegWideMinDPad = 64;

template <int D_PAD, bool SEG = false>
static inline int launch_mha_prefill(hipStream_t stream, const _Float16 *Q,
                                     const _Float16 *K, const _Float16 *V,
                                     _Float16 *O, int B, int N, int sq, int skv,
                                     int d, int max_seq, float scale,
                                     const int64_t *q_seg = nullptr,
                                     const int64_t *k_seg = nullptr) {
  constexpr int NW = SEG && D_PAD >= kMhaSegWideMinDPad ? kMhaSegNW : kMhaNW;
  const int rows = NW * kMhaMT * 16;
  const int num_q_tiles = (sq + rows - 1) / rows;
  dim3 grid(num_q_tiles * B, N);
  const size_t smem = mha_prefill_smem_bytes(NW, kMhaBKV, D_PAD, kMhaMT, SEG);
  (void)hipGetLastError();
  mha_flash_prefill_kernel<NW, kMhaBKV, D_PAD, kMhaMT, SEG>
      <<<grid, NW * 32, smem, stream>>>(Q, K, V, O, N, sq, skv, d, max_seq,
                                        scale, q_seg, k_seg);
  return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

template <int D_PAD, bool SEG>
static inline int launch_mha_prefill_t(hipStream_t stream, const _Float16 *Q,
                                       const _Float16 *K, const _Float16 *V,
                                       _Float16 *O, int B, int N, int sq,
                                       int skv, int d, int max_seq, float scale,
                                       const int64_t *q_seg,
                                       const int64_t *k_seg) {
  constexpr int NW = 8;
  constexpr int WAVES = D_PAD <= 48 ? 7 : 5;
  const int rows = NW * 16;
  const int num_q_tiles = (sq + rows - 1) / rows;
  dim3 grid(num_q_tiles * B, N);
  const size_t smem = mha_prefill_t_smem_bytes(D_PAD, SEG);
  (void)hipGetLastError();
  mha_flash_prefill_t_kernel<NW, D_PAD, SEG, WAVES>
      <<<grid, NW * 32, smem, stream>>>(Q, K, V, O, N, sq, skv, d, max_seq,
                                        scale, q_seg, k_seg);
  return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

}  // namespace

// hip_mha_flash_prefill: fused non-causal FA-2 prefill for MultiHeadAttention.
// Q [B,sq,N,d], K/V [B,N,max_seq,d] (BNSD), O [B,sq,N,d]; fp16. Returns 0 on
// success, -1 if the head dim is unsupported (d_pad > 256).
extern "C" int hip_mha_flash_prefill(void *stream, const void *Q,
                                     const void *Kcache, const void *Vcache,
                                     void *O, int B, int N, int sq, int skv,
                                     int d, int max_seq, float scale) {
  hipStream_t s = reinterpret_cast<hipStream_t>(stream);
  const _Float16 *q = reinterpret_cast<const _Float16 *>(Q);
  const _Float16 *k = reinterpret_cast<const _Float16 *>(Kcache);
  const _Float16 *v = reinterpret_cast<const _Float16 *>(Vcache);
  _Float16 *o = reinterpret_cast<_Float16 *>(O);
  const int d_pad = ((d + 15) / 16) * 16;

  if (d % 8 == 0 && d_pad == 64)
    return launch_mha_prefill_t<64, false>(s, q, k, v, o, B, N, sq, skv, d,
                                           max_seq, scale, nullptr, nullptr);
  if (d % 8 == 0 && d_pad == 80)
    return launch_mha_prefill_t<80, false>(s, q, k, v, o, B, N, sq, skv, d,
                                           max_seq, scale, nullptr, nullptr);

  switch (d_pad) {
  case 16:  return launch_mha_prefill<16>(s, q, k, v, o, B, N, sq, skv, d, max_seq, scale);
  case 32:  return launch_mha_prefill<32>(s, q, k, v, o, B, N, sq, skv, d, max_seq, scale);
  case 48:  return launch_mha_prefill<48>(s, q, k, v, o, B, N, sq, skv, d, max_seq, scale);
  case 64:  return launch_mha_prefill<64>(s, q, k, v, o, B, N, sq, skv, d, max_seq, scale);
  case 80:  return launch_mha_prefill<80>(s, q, k, v, o, B, N, sq, skv, d, max_seq, scale);
  case 96:  return launch_mha_prefill<96>(s, q, k, v, o, B, N, sq, skv, d, max_seq, scale);
  case 112: return launch_mha_prefill<112>(s, q, k, v, o, B, N, sq, skv, d, max_seq, scale);
  case 128: return launch_mha_prefill<128>(s, q, k, v, o, B, N, sq, skv, d, max_seq, scale);
  case 256: return launch_mha_prefill<256>(s, q, k, v, o, B, N, sq, skv, d, max_seq, scale);
  default:
    fprintf(stderr, "[hip_mha_flash_prefill] unsupported head dim d=%d (d_pad=%d)\n",
            d, d_pad);
    return -1;
  }
}

// hip_mha_flash_prefill_seg: hip_mha_flash_prefill where query q attends only
// to the keys k with q_seg[q] == k_seg[k]. q_seg [sq] and k_seg [skv] are
// device int64 vectors. Same layouts and return codes; d_pad up to 80 (wider
// head dims spill even at the lowered wave target).
extern "C" int hip_mha_flash_prefill_seg(void *stream, const void *Q,
                                         const void *Kcache, const void *Vcache,
                                         void *O, int B, int N, int sq, int skv,
                                         int d, int max_seq, float scale,
                                         const int64_t *q_seg,
                                         const int64_t *k_seg) {
  hipStream_t s = reinterpret_cast<hipStream_t>(stream);
  const _Float16 *q = reinterpret_cast<const _Float16 *>(Q);
  const _Float16 *k = reinterpret_cast<const _Float16 *>(Kcache);
  const _Float16 *v = reinterpret_cast<const _Float16 *>(Vcache);
  _Float16 *o = reinterpret_cast<_Float16 *>(O);
  if (!q_seg || !k_seg)
    return -1;
  const int d_pad = ((d + 15) / 16) * 16;

  if (d % 8 == 0 && d_pad == 64)
    return launch_mha_prefill_t<64, true>(s, q, k, v, o, B, N, sq, skv, d,
                                          max_seq, scale, q_seg, k_seg);
  if (d % 8 == 0 && d_pad == 80)
    return launch_mha_prefill_t<80, true>(s, q, k, v, o, B, N, sq, skv, d,
                                          max_seq, scale, q_seg, k_seg);

#define MHA_SEG_CASE(DP)                                                        \
  case DP:                                                                     \
    return launch_mha_prefill<DP, true>(s, q, k, v, o, B, N, sq, skv, d,       \
                                        max_seq, scale, q_seg, k_seg)
  switch (d_pad) {
    MHA_SEG_CASE(16);
    MHA_SEG_CASE(32);
    MHA_SEG_CASE(48);
    MHA_SEG_CASE(64);
    MHA_SEG_CASE(80);
  default:
    fprintf(stderr,
            "[hip_mha_flash_prefill_seg] unsupported head dim d=%d (d_pad=%d)\n",
            d, d_pad);
    return -1;
  }
#undef MHA_SEG_CASE
}
