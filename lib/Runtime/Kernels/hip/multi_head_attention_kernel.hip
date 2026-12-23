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
//
// Optional id mask (the frame mask of Qwen-VL vision encoders): query q keeps
// key k only when row_ids[q] == col_ids[k]; a length-1 id vector broadcasts.
// Frames are contiguous runs of patches, so a block whose rows share one id
// classifies each KV tile once: every key matches (no per-element work), none
// does (the tile is skipped), or mixed (the block builds a per-key row bitmask
// in LDS and the softmax tests one bit per score).
//===----------------------------------------------------------------------===//

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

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
// grows with the D_PAD / kWmmaTile tile count. MASKED is a template parameter
// so the unmasked kernel carries none of the id-mask state.
template <int NW, int BKV, int D_PAD, int MT, bool MASKED>
__global__ void __launch_bounds__(NW * 32)
__attribute__((amdgpu_waves_per_eu(D_PAD <= 32 ? 9 : (D_PAD <= 48 ? 7 : 6))))
mha_flash_prefill_kernel(
    const _Float16 *__restrict__ Q,       // [B, sq, N, d]
    const _Float16 *__restrict__ Kcache,  // [B, N, max_seq, d]
    const _Float16 *__restrict__ Vcache,  // [B, N, max_seq, d]
    _Float16 *__restrict__ O,             // [B, sq, N, d]
    int N, int sq, int skv, int d, int max_seq, float scale,
    const int64_t *__restrict__ row_ids,  // [sq] or [1]; MASKED only
    const int64_t *__restrict__ col_ids,  // [skv] or [1]; MASKED only
    int row_ids_len, int col_ids_len) {
  constexpr int ROWS = NW * MT * kWmmaTile;   // query rows per block
  constexpr int S_TILES_J = BKV / kWmmaTile;  // key-tiles per KV block
  constexpr int D_TILES = D_PAD / kWmmaTile;  // padded head-dim tiles
  constexpr int P_STR = BKV + 2;              // P_lds row stride (bank pad)
  constexpr int KV_STR = D_PAD + 2;           // V_lds row stride (bank pad)
  static_assert(ROWS <= NW * 32 && BKV <= NW * 32,
                "one thread stages each row id and each key id");
  static_assert(ROWS % 32 == 0 && kWmmaTile <= 32,
                "row masks are 32-bit words; an M-tile sits in one word");
  constexpr int MASK_WORDS = ROWS / 32;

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
  int64_t *rid_lds = reinterpret_cast<int64_t *>(
      smem_mha + (size_t)BKV * KV_STR * sizeof(_Float16) +
      (size_t)ROWS * P_STR * sizeof(_Float16));
  int64_t *cid_lds = rid_lds + ROWS;
  // kmask_lds[w * BKV + j]: bit r set when row w*32+r keeps key j of the tile.
  uint32_t *kmask_lds = reinterpret_cast<uint32_t *>(cid_lds + BKV);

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

  // Keep unmasked prefill's compact output state. The masked kernel keeps
  // its unnormalized output in fp32 to avoid overflow before the divide.
  using OutputScalar = std::conditional_t<MASKED, float, _Float16>;
  using OutputVector = std::conditional_t<MASKED, float8_t, half8_t>;
  OutputVector O_h[MT][D_TILES] = {};
  float m_reg[MT][8];
  float l_reg[MT][8];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      m_reg[mt][e] = -INFINITY;
      l_reg[mt][e] = 0.0f;
    }

  // Non-causal: every query attends to all keys [0, skv), less the id mask.
  const int num_tiles = (skv + BKV - 1) / BKV;
  constexpr bool masked = MASKED;
  auto row_id_at = [&](int q) {
    return row_ids[row_ids_len == 1 ? 0 : min(q, sq - 1)];
  };
  auto col_id_at = [&](int k) { return col_ids[col_ids_len == 1 ? 0 : k]; };

  // r0 is the block's first row id; row_uniform says every row shares it.
  // match_count counts the next tile's in-range keys whose id equals r0.
  int64_t r0 = 0;
  bool row_uniform = true;
  int match_count = 0;
  if (masked) {
    r0 = row_id_at(q_start);
    bool same = true;
    if (tid < ROWS) {
      const int64_t r = row_id_at(q_start + tid);
      rid_lds[tid] = r;
      same = r == r0;
    }
    row_uniform = __syncthreads_and(same);
    bool hit = false;
    if (tid < BKV && tid < skv) {
      const int64_t c = col_id_at(tid);
      cid_lds[tid] = c;
      hit = c == r0;
    }
    match_count = __syncthreads_count(hit);
  }

  for (int t = 0; t < num_tiles; ++t) {
    const int kv0 = t * BKV;
    const int tile_keys = min(BKV, skv - kv0);
    const bool skip_tile = masked && row_uniform && match_count == 0;
    const bool mixed_tile =
        masked && !(row_uniform && match_count == tile_keys);

    if (!skip_tile) {
    // Mixed tiles only: turn the ids into one row bitmask per key, so the
    // softmax tests a bit instead of holding 64-bit ids in registers.
    if (mixed_tile) {
      for (int i = tid; i < MASK_WORDS * BKV; i += NW * 32) {
        const int j = i % BKV;
        const int w = i / BKV;
        const int64_t c = cid_lds[j];
        uint32_t bits = 0;
#pragma unroll 8
        for (int r = 0; r < 32; ++r)
          bits |= (uint32_t)(rid_lds[w * 32 + r] == c) << r;
        kmask_lds[i] = bits;
      }
      __syncthreads();
    }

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

    // ---- online softmax (per M-tile, intra-wave); fold corr into O_h ----
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      // keep[sj] bit r: this M-tile's row r keeps this lane's key of key-tile
      // sj (all ones outside mixed tiles).
      const int mrow = pbase + mt * kWmmaTile;
      uint32_t keep[S_TILES_J];
#pragma unroll
      for (int sj = 0; sj < S_TILES_J; ++sj)
        keep[sj] = mixed_tile ? kmask_lds[(mrow / 32) * BKV + sj * kWmmaTile +
                                          wmma_lane] >>
                                    (mrow % 32)
                              : ~0u;
      float corr_e[8];
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int row = hipdnn_wmma_acc_row(pair, e);
        float rmax = -INFINITY;
#pragma unroll
        for (int sj = 0; sj < S_TILES_J; ++sj) {
          const int kv_pos = kv0 + sj * kWmmaTile + wmma_lane;
          if (kv_pos >= skv || !((keep[sj] >> row) & 1u))
            S_reg[mt][sj][e] = -INFINITY;
          rmax = fmaxf(rmax, S_reg[mt][sj][e]);
        }
        rmax = fmaxf(rmax, __shfl_xor(rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor(rmax, 2));
        rmax = fmaxf(rmax, __shfl_xor(rmax, 4));
        rmax = fmaxf(rmax, __shfl_xor(rmax, 8));

        // A row with no kept key so far keeps m = -inf; exponentiate against 0
        // there so its p and corr come out 0 instead of NaN.
        const float m_old = m_reg[mt][e];
        const float m_new = fmaxf(m_old, rmax);
        const float m_ref = (masked && m_new == -INFINITY) ? 0.0f : m_new;
        const float corr = exp2f(m_old - m_ref);
        corr_e[e] = corr;

        float rsum = 0.0f;
#pragma unroll
        for (int sj = 0; sj < S_TILES_J; ++sj) {
          const float p = exp2f(S_reg[mt][sj][e] - m_ref);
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
              static_cast<OutputScalar>((float)O_h[mt][tj][e] * corr_e[e]);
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
          O_h[mt][tj][e] = static_cast<OutputScalar>(Of[mt][e]);
    }
    }  // !skip_tile

    // WAR: V_lds and cid_lds are reused by the next tile. With a mask, the
    // barrier also counts the next tile's keys in the block's frame.
    if (masked) {
      const int nk0 = kv0 + BKV;
      bool hit = false;
      if (tid < BKV && nk0 + tid < skv) {
        const int64_t c = col_id_at(nk0 + tid);
        cid_lds[tid] = c;
        hit = c == r0;
      }
      match_count = __syncthreads_count(hit);
    } else {
      __syncthreads();
    }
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

static inline size_t mha_prefill_smem_bytes(int nw, int bkv, int d_pad, int mt,
                                            bool masked) {
  const size_t v_lds = (size_t)bkv * (d_pad + 2) * sizeof(_Float16);
  const size_t p_lds = (size_t)(nw * mt * 16) * (bkv + 2) * sizeof(_Float16);
  if (!masked)
    return v_lds + p_lds;
  const size_t id_lds = (size_t)(nw * mt * 16 + bkv) * sizeof(int64_t);
  const size_t mask_lds = (size_t)(nw * mt * 16 / 32) * bkv * sizeof(uint32_t);
  return v_lds + p_lds + id_lds + mask_lds;
}

// Default launch config (correctness-first; autotune can be layered later).
// rows/block = NW*MT*16 = 64; V+P LDS at d_pad=80,BKV=64 ~= 19 KB.
constexpr int kMhaNW = 4;
constexpr int kMhaBKV = 64;
constexpr int kMhaMT = 1;

template <int D_PAD>
static inline int launch_mha_prefill(hipStream_t stream, const _Float16 *Q,
                                     const _Float16 *K, const _Float16 *V,
                                     _Float16 *O, int B, int N, int sq, int skv,
                                     int d, int max_seq, float scale,
                                     const int64_t *row_ids,
                                     const int64_t *col_ids, int row_ids_len,
                                     int col_ids_len) {
  const int rows = kMhaNW * kMhaMT * 16;
  const int num_q_tiles = (sq + rows - 1) / rows;
  dim3 grid(num_q_tiles * B, N);
  const bool masked = row_ids != nullptr;
  const size_t smem =
      mha_prefill_smem_bytes(kMhaNW, kMhaBKV, D_PAD, kMhaMT, masked);
  (void)hipGetLastError();
  if (masked)
    mha_flash_prefill_kernel<kMhaNW, kMhaBKV, D_PAD, kMhaMT, true>
        <<<grid, kMhaNW * 32, smem, stream>>>(Q, K, V, O, N, sq, skv, d,
                                              max_seq, scale, row_ids, col_ids,
                                              row_ids_len, col_ids_len);
  else
    mha_flash_prefill_kernel<kMhaNW, kMhaBKV, D_PAD, kMhaMT, false>
        <<<grid, kMhaNW * 32, smem, stream>>>(Q, K, V, O, N, sq, skv, d,
                                              max_seq, scale, nullptr, nullptr,
                                              0, 0);
  return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

// S [heads, sq, skv] fp32: S[h,q,k] = -inf where row_ids[q] != col_ids[k].
__global__ void mha_id_mask_f32_kernel(float *__restrict__ S, int heads, int sq,
                                       int skv, const int64_t *__restrict__ row_ids,
                                       const int64_t *__restrict__ col_ids,
                                       int row_ids_len, int col_ids_len) {
  const int64_t total = (int64_t)heads * sq * skv;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (int64_t)gridDim.x * blockDim.x) {
    const int k = (int)(i % skv);
    const int q = (int)((i / skv) % sq);
    if (row_ids[row_ids_len == 1 ? 0 : q] != col_ids[col_ids_len == 1 ? 0 : k])
      S[i] = -INFINITY;
  }
}

}  // namespace

extern "C" int hip_mha_id_mask_f32(void *stream, void *S, int heads, int sq,
                                   int skv, const void *row_ids,
                                   const void *col_ids, int row_ids_len,
                                   int col_ids_len) {
  const int64_t total = (int64_t)heads * sq * skv;
  if (total <= 0) return 0;
  const int block = 256;
  const int grid = (int)std::min<int64_t>((total + block - 1) / block, 65535);
  (void)hipGetLastError();
  mha_id_mask_f32_kernel<<<grid, block, 0, reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<float *>(S), heads, sq, skv,
      reinterpret_cast<const int64_t *>(row_ids),
      reinterpret_cast<const int64_t *>(col_ids), row_ids_len, col_ids_len);
  return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

// hip_mha_flash_prefill: fused non-causal FA-2 prefill for MultiHeadAttention.
// Q [B,sq,N,d], K/V [B,N,max_seq,d] (BNSD), O [B,sq,N,d]; fp16. row_ids /
// col_ids (i64, length sq / skv or 1) are an optional id mask; pass null for
// none. Returns 0 on success, -1 if the head dim is unsupported (d_pad > 256)
// or an id vector has the wrong length.
extern "C" int hip_mha_flash_prefill(void *stream, const void *Q,
                                     const void *Kcache, const void *Vcache,
                                     void *O, int B, int N, int sq, int skv,
                                     int d, int max_seq, float scale,
                                     const void *row_ids, const void *col_ids,
                                     int row_ids_len, int col_ids_len) {
  if (!hip_mha_flash_prefill_supports_head_dim(d))
    return -1;
  hipStream_t s = reinterpret_cast<hipStream_t>(stream);
  const _Float16 *q = reinterpret_cast<const _Float16 *>(Q);
  const _Float16 *k = reinterpret_cast<const _Float16 *>(Kcache);
  const _Float16 *v = reinterpret_cast<const _Float16 *>(Vcache);
  _Float16 *o = reinterpret_cast<_Float16 *>(O);
  const int64_t *rid = reinterpret_cast<const int64_t *>(row_ids);
  const int64_t *cid = reinterpret_cast<const int64_t *>(col_ids);
  const int d_pad = ((d + 15) / 16) * 16;
  if ((rid == nullptr) != (cid == nullptr) ||
      (rid && ((row_ids_len != 1 && row_ids_len != sq) ||
               (col_ids_len != 1 && col_ids_len != skv)))) {
    fprintf(stderr,
            "[hip_mha_flash_prefill] bad id mask: row_ids=%p len %d (sq %d), "
            "col_ids=%p len %d (skv %d)\n",
            row_ids, row_ids_len, sq, col_ids, col_ids_len, skv);
    return -1;
  }

#define MHA_LAUNCH(DP)                                                         \
  launch_mha_prefill<DP>(s, q, k, v, o, B, N, sq, skv, d, max_seq, scale, rid, \
                         cid, row_ids_len, col_ids_len)
  switch (d_pad) {
  case 16:  return MHA_LAUNCH(16);
  case 32:  return MHA_LAUNCH(32);
  case 48:  return MHA_LAUNCH(48);
  case 64:  return MHA_LAUNCH(64);
  case 80:  return MHA_LAUNCH(80);
  case 96:  return MHA_LAUNCH(96);
  case 112: return MHA_LAUNCH(112);
  case 128: return MHA_LAUNCH(128);
  case 256: return MHA_LAUNCH(256);
#undef MHA_LAUNCH
  default:
    fprintf(stderr, "[hip_mha_flash_prefill] unsupported head dim d=%d (d_pad=%d)\n",
            d, d_pad);
    return -1;
  }
}

//===----------------------------------------------------------------------===//
// BSND flash prefill: Q, K, V and O all in the projections' [B, S, N, d]
// layout, so nothing is transposed on the way in or out.
//
// The transposed-score formulation of gqa_kernel.hip's v6x prefill, reduced
// to what MHA needs (non-causal, no window, sink or key bias, one 16-query
// tile per wave). The scores are computed as S^T = K Q^T by swapping the
// WMMA operands, so in the accumulator layout a lane owns one query and holds
// keys along its registers:
//   * the row max and row sum reduce in registers plus one exchange with the
//     other half-wave, instead of a four-step shuffle per row;
//   * m, l and the rescale factor are one value per lane;
//   * P^T is the B operand of O^T = V^T P^T straight from registers, so P
//     never goes through LDS. On the gfx11 encoding a lane holds only the 8
//     keys of its parity; the WMMA computes each half-wave's accumulator rows
//     from that half's own B lanes, so each half puts its own 8 keys first and
//     V^T is staged with the matching per-row key order (see mhaVtPos).
// K and V^T are staged in LDS once per block and shared by its waves. O is
// accumulated in fp32 across key tiles.
//
// Head dims that are not a multiple of 16 run on the next multiple, the tail
// staged as zeros. d must be a multiple of 8 and the four base pointers 16-byte
// aligned, so every global access is a whole 16-byte chunk; the entry point
// declines anything else and the caller keeps the transposing path.
//===----------------------------------------------------------------------===//

namespace {

typedef _Float16 mha_frag_t
    __attribute__((ext_vector_type(HIPDNN_WMMA_FRAG_ELEMS), aligned(16)));
typedef _Float16 mha_half8_t __attribute__((ext_vector_type(8), aligned(16)));

// Exchanges a value with lane ^ 16 on the VALU; __shfl_xor goes through
// ds_bpermute. On gfx11 / gfx11.5 the tied "old" operand is copied by inline
// asm: a compiler-made copy can be dual-issued with an unrelated move into a
// VOPD pair that loses the interlock on its source (LLVM #220348), and the
// swap then exchanges a stale value (see v6_swap_halves in gqa_kernel.hip).
__device__ __forceinline__ int mha_swap_halves(int x) {
#if HIPDNN_HAS_WMMA && HIPDNN_WMMA_FRAG_ELEMS != 8
  int old;
  asm("v_mov_b32 %0, %1" : "=v"(old) : "v"(x));
  return __builtin_amdgcn_permlanex16(old, x, 0x76543210u, 0xfedcba98u, false,
                                      false);
#elif HIPDNN_HAS_WMMA
  return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false,
                                      false);
#else
  return __shfl_xor(x, 16);
#endif
}

__device__ __forceinline__ float mha_swap_halves(float x) {
  return __builtin_bit_cast(float, mha_swap_halves(__builtin_bit_cast(int, x)));
}

// Position of key `key` (within the tile) in V^T row `dd`. On gfx11 each
// 16-key block of a row holds the 8 keys of the row's parity first, which is
// the order the half-wave computing that row puts P^T in.
__device__ __forceinline__ int mhaVtPos(int key, int dd) {
#if HIPDNN_WMMA_FRAG_ELEMS != 8
  return (key & ~15) + ((key & 15) >> 1) + (((key ^ dd) & 1) << 3);
#else
  (void)dd;
  return key;
#endif
}

// A WMMA operand read from a 16-byte-aligned address (half16_t asks for the
// vector's natural 32).
__device__ __forceinline__ half16_t mhaFragAt(const _Float16 *p) {
  return *reinterpret_cast<const mha_frag_t *>(p);
}

// Feeds NF WMMA operands to use(f, frag) in order with at most RING LDS reads
// in flight. Left alone, the scheduler issues every fragment read of a GEMM
// step first, and holding them all at once can spill; the sched_barrier keeps
// the next reads below the WMMA that frees their slot. As v6_frag_stream in
// gqa_kernel.hip.
template <int NF, int RING, typename Load, typename Use>
__device__ __forceinline__ void mhaFragStream(Load &&load, Use &&use) {
  constexpr int R = RING < NF ? RING : NF;
  typedef int dw_t __attribute__((ext_vector_type(sizeof(half16_t) / 4)));
  dw_t ring[R];
#pragma unroll
  for (int f = 0; f < R; ++f) ring[f] = __builtin_bit_cast(dw_t, load(f));
#pragma unroll
  for (int f = 0; f < NF; ++f) {
    dw_t x = ring[f % R];
    if (f + R < NF) ring[f % R] = __builtin_bit_cast(dw_t, load(f + R));
    asm("" : "+v"(x));
    use(f, __builtin_bit_cast(half16_t, x));
#if HIPDNN_HAS_WMMA
    __builtin_amdgcn_sched_barrier(0);
#endif
  }
}

// Fragment reads in flight: the 8-half fragments of the gfx12-style encoding
// leave room for one more.
constexpr int kMhaFragRing = HIPDNN_WMMA_FRAG_ELEMS == 8 ? 3 : 2;

// This lane's fragment of the 16 consecutive elements of `row` at `base`,
// zero past `d` (a multiple of 8, so a fragment is whole, half or empty).
__device__ __forceinline__ half16_t mhaLoadFrag(const _Float16 *row, int base,
                                                int k_off, int d) {
  const int start = base + k_off;
  if (start + HIPDNN_WMMA_FRAG_ELEMS <= d)
    return mhaFragAt(row + start);
  half16_t r{};
  if (start + 8 <= d) {
    const mha_half8_t lo = *reinterpret_cast<const mha_half8_t *>(row + start);
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = lo[i];
  }
  return r;
}

template <int D_PAD, int NW, int BKV>
__global__ void __launch_bounds__(NW * 32)
mha_flash_bsnd_kernel(const _Float16 *__restrict__ Q,
                      const _Float16 *__restrict__ K,
                      const _Float16 *__restrict__ V,
                      _Float16 *__restrict__ O, int N, int sq, int skv, int d,
                      float scale_log2, int kvBnsd) {
  constexpr int kTile = 16;
  constexpr int D_TILES = D_PAD / kTile;
  constexpr int S_TILES = BKV / kTile;
  constexpr int kChunks = D_PAD / 8;     // 16-byte chunks per staged row
  constexpr int K_STR = D_PAD + 8;       // halves; rows stay 16-byte aligned
  constexpr int VT_STR = BKV + 8;
  constexpr int kThreads = NW * 32;
  constexpr int kAcc = 8;
  static_assert(BKV % kTile == 0 && D_PAD % kTile == 0, "whole WMMA tiles");

  __shared__ __align__(16) _Float16 K_lds[BKV * K_STR];
  __shared__ __align__(16) _Float16 Vt_lds[D_PAD * VT_STR];

  const int head = blockIdx.y;
  const int batch = blockIdx.z;
  const int tid = threadIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(tid / 32);
  const int lane = tid % 32;
  const int col = lane % kTile;
  const int pair = lane / kTile;
  const int k_off = hipdnn_wmma_k_off(pair);

  const size_t rowStride = static_cast<size_t>(N) * d; // one sequence position
  // K/V are either in place, [B, skv, N, d], where consecutive keys of a head
  // are a whole position apart, or [B, N, skv, d] with a head's keys back to
  // back. Every block of a head stages all of that head's keys, so they are
  // read once per block: in place that is from N times the address range, at
  // one fixed offset within every position.
  const size_t kvStride = kvBnsd ? static_cast<size_t>(d) : rowStride;
  const size_t kvHead =
      kvBnsd ? (static_cast<size_t>(batch) * N + head) * skv * d
             : static_cast<size_t>(batch) * skv * rowStride + head * d;
  const _Float16 *kBase = K + kvHead;
  const _Float16 *vBase = V + kvHead;

  const int q = (blockIdx.x * NW + wave) * kTile + col;
  const bool qValid = q < sq;
  const _Float16 *qRow =
      Q + (static_cast<size_t>(batch) * sq + (qValid ? q : 0)) * rowStride +
      head * d;

  // Q^T as the B operand of S^T = K Q^T: column = this lane's query.
  half16_t Qf[D_TILES];
#pragma unroll
  for (int tk = 0; tk < D_TILES; ++tk)
    Qf[tk] = qValid ? mhaLoadFrag(qRow, tk * kTile, k_off, d) : half16_t{};

  // O^T: this lane's column is its query, element e is head-dim row
  // tj * 16 + acc_row(pair, e).
  float8_t Oacc[D_TILES];
#pragma unroll
  for (int tj = 0; tj < D_TILES; ++tj) Oacc[tj] = float8_t{};
  float m = -INFINITY, l = 0.0f;

  // K/V staging. Chunk r of a thread is i = tid + r * kThreads. K is staged
  // row-major (chunk i is row i / kChunks); V transposed, with consecutive
  // lanes on consecutive keys of one head-dim chunk so that their scalar
  // writes land on one V^T row. Chunks past d or skv are zero. Up to
  // kPrefetchMaxD the next tile is loaded into registers while this one is
  // computed, so the global latency is behind the WMMAs rather than in front
  // of a barrier; the wider heads have no registers to spare for it.
  constexpr int kPrefetchMaxD = 96;
  constexpr bool kPrefetch = D_PAD <= kPrefetchMaxD;
  constexpr int kStage = BKV * kChunks;
  constexpr int kPerThr = (kStage + kThreads - 1) / kThreads;
  mha_half8_t kReg[kPerThr], vReg[kPerThr];
  auto loadTile = [&](int kv0) {
    const int keys = min(BKV, skv - kv0);
#pragma unroll
    for (int r = 0; r < kPerThr; ++r) {
      const int i = tid + r * kThreads;
      kReg[r] = mha_half8_t{};
      vReg[r] = mha_half8_t{};
      if (kStage % kThreads == 0 || i < kStage) {
        const int kr = i / kChunks, kc = i % kChunks;
        if (kr < keys && kc * 8 < d)
          kReg[r] = *reinterpret_cast<const mha_half8_t *>(
              kBase + static_cast<size_t>(kv0 + kr) * kvStride + kc * 8);
        const int vr = i % BKV, vc = i / BKV;
        if (vr < keys && vc * 8 < d)
          vReg[r] = *reinterpret_cast<const mha_half8_t *>(
              vBase + static_cast<size_t>(kv0 + vr) * kvStride + vc * 8);
      }
    }
  };
  auto storeTile = [&]() {
#pragma unroll
    for (int r = 0; r < kPerThr; ++r) {
      const int i = tid + r * kThreads;
      if (kStage % kThreads == 0 || i < kStage) {
        const int kr = i / kChunks, kc = i % kChunks;
        *reinterpret_cast<mha_half8_t *>(&K_lds[kr * K_STR + kc * 8]) = kReg[r];
        const int vr = i % BKV, vc = i / BKV;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int dd = vc * 8 + e;
          Vt_lds[dd * VT_STR + mhaVtPos(vr, dd)] = vReg[r][e];
        }
      }
    }
  };

  if (kPrefetch) {
    loadTile(0);
    storeTile();
    __syncthreads();
  }
  for (int kv0 = 0; kv0 < skv; kv0 += BKV) {
    const int keys = min(BKV, skv - kv0);
    const bool hasNext = kv0 + BKV < skv;
    if (!kPrefetch) {
      __syncthreads(); // every wave is done with the previous tile
      loadTile(kv0);
      storeTile();
      __syncthreads();
    } else if (hasNext) {
      loadTile(kv0 + BKV);
    }

    // S^T sub-tiles: rows are keys kv0 + sj*16 + acc_row(pair, e). Head-dim
    // tile outer, key block inner, so consecutive WMMAs accumulate into
    // different S tiles.
    float8_t S[S_TILES];
#pragma unroll
    for (int sj = 0; sj < S_TILES; ++sj) S[sj] = float8_t{};
    mhaFragStream<S_TILES * D_TILES, kMhaFragRing>(
        [&](int f) {
          return mhaFragAt(&K_lds[((f % S_TILES) * kTile + col) * K_STR +
                                  (f / S_TILES) * kTile + k_off]);
        },
        [&](int f, const half16_t &kf) {
          S[f % S_TILES] = HIPDNN_WMMA_F32_16X16X16_F16(kf, Qf[f / S_TILES],
                                                        S[f % S_TILES]);
        });
    if (keys < BKV) {
#pragma unroll
      for (int sj = 0; sj < S_TILES; ++sj)
#pragma unroll
        for (int e = 0; e < kAcc; ++e)
          if (sj * kTile + hipdnn_wmma_acc_row(pair, e) >= keys)
            S[sj][e] = -INFINITY;
    }

    // Online softmax. Scores stay unscaled and m is kept in scaled log2
    // units: the entry point takes only a positive scale, so the max commutes
    // with it.
    float rmax = -INFINITY;
#pragma unroll
    for (int sj = 0; sj < S_TILES; ++sj)
#pragma unroll
      for (int e = 0; e < kAcc; ++e) rmax = fmaxf(rmax, S[sj][e]);
    rmax = fmaxf(rmax, mha_swap_halves(rmax));
    const float mNew = fmaxf(m, rmax * scale_log2);
    // Every exponent is <= 0, so the raw v_exp_f32 needs no range fixup.
    const float corr = __builtin_amdgcn_exp2f(m - mNew);

#pragma unroll
    for (int tj = 0; tj < D_TILES; ++tj)
#pragma unroll
      for (int e = 0; e < kAcc; ++e) Oacc[tj][e] *= corr;

    // O^T += V^T P^T, one key block at a time: its P^T fragment is built
    // right before the WMMAs that read it, so only one is live. A is V^T row
    // tj*16 + col over the block.
    typedef int int8v_t __attribute__((ext_vector_type(8)));
    typedef _Float16 half2v_t __attribute__((ext_vector_type(2)));
    float rsum = 0.0f;
#pragma unroll
    for (int sj = 0; sj < S_TILES; ++sj) {
      _Float16 own[kAcc];
#pragma unroll
      for (int e = 0; e < kAcc; ++e) {
        const float p = __builtin_amdgcn_exp2f(fmaf(S[sj][e], scale_log2, -mNew));
        rsum += p;
        own[e] = static_cast<_Float16>(p);
      }
      half16_t pf;
#if HIPDNN_WMMA_FRAG_ELEMS == 8
#pragma unroll
      for (int e = 0; e < kAcc; ++e) pf[e] = own[e];
#else
      // This half-wave's own 8 keys first, the other parity from lane ^ 16.
      int8v_t pk;
#pragma unroll
      for (int j = 0; j < kAcc / 2; ++j)
        pk[j] = __builtin_bit_cast(int, half2v_t{own[2 * j], own[2 * j + 1]});
#pragma unroll
      for (int j = 0; j < kAcc / 2; ++j)
        pk[kAcc / 2 + j] = mha_swap_halves(pk[j]);
      pf = __builtin_bit_cast(half16_t, pk);
#endif
      mhaFragStream<D_TILES, kMhaFragRing>(
          [&](int tj) {
            return mhaFragAt(
                &Vt_lds[(tj * kTile + col) * VT_STR + sj * kTile + k_off]);
          },
          [&](int tj, const half16_t &vf) {
            Oacc[tj] = HIPDNN_WMMA_F32_16X16X16_F16(vf, pf, Oacc[tj]);
          });
    }
    rsum += mha_swap_halves(rsum);
    l = l * corr + rsum;
    m = mNew;

    if (kPrefetch && hasNext) {
      __syncthreads(); // every wave is done reading this tile
      storeTile();
      __syncthreads();
    }
  }

  if (!qValid)
    return;
  const float invL = 1.0f / fmaxf(l, 1e-20f);
  _Float16 *oRow =
      O + (static_cast<size_t>(batch) * sq + q) * rowStride + head * d;
#pragma unroll
  for (int tj = 0; tj < D_TILES; ++tj)
#pragma unroll
    for (int e = 0; e < kAcc; ++e) {
      const int dd = tj * kTile + hipdnn_wmma_acc_row(pair, e);
      if (dd < d)
        oRow[dd] = static_cast<_Float16>(Oacc[tj][e] * invL);
    }
}

template <int D_PAD, int NW, int BKV>
int launchMhaBsnd(hipStream_t stream, const _Float16 *q, const _Float16 *k,
                  const _Float16 *v, _Float16 *o, int B, int N, int sq, int skv,
                  int d, float scale, int kvBnsd) {
  constexpr float kLog2eF = 1.4426950408889634f;
  const dim3 grid((sq + NW * 16 - 1) / (NW * 16), N, B);
  (void)hipGetLastError();
  mha_flash_bsnd_kernel<D_PAD, NW, BKV><<<grid, NW * 32, 0, stream>>>(
      q, k, v, o, N, sq, skv, d, scale * kLog2eF, kvBnsd);
  // -1, not the hipError_t: callers take every positive return as a decline
  // (hipErrorInvalidValue is 1) and would fall back to the transposing path.
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr,
            "error: [hip_mha_flash_prefill_bsnd%s] kernel launch failed (%s): "
            "D_PAD=%d B=%d N=%d sq=%d skv=%d d=%d\n",
            kvBnsd ? "_kv" : "", hipGetErrorString(err), D_PAD, B, N, sq, skv,
            d);
    return -1;
  }
  return 0;
}

// Both entry points: kvBnsd is 0 for K/V [B,skv,N,d], 1 for [B,N,skv,d].
int mhaFlashBsnd(void *stream, const void *Q, const void *K, const void *V,
                 void *O, int B, int N, int sq, int skv, int d, float scale,
                 int kvBnsd) {
  auto aligned16 = [](const void *p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0;
  };
  // Zero-byte tensors can come with null pointers, so empty shapes go first.
  if (B <= 0 || N <= 0 || sq <= 0 || d <= 0)
    return 0;
  if (!Q || !K || !V || !O) {
    fprintf(stderr,
            "error: [hip_mha_flash_prefill_bsnd%s] null argument: Q=%p K=%p "
            "V=%p O=%p (B=%d N=%d sq=%d skv=%d d=%d)\n",
            kvBnsd ? "_kv" : "", Q, K, V, O, B, N, sq, skv, d);
    return -1;
  }
  // The online softmax needs scale > 0.
  if (!hip_mha_flash_prefill_bsnd_supports(skv, d, scale) || !aligned16(Q) ||
      !aligned16(K) || !aligned16(V) || !aligned16(O))
    return 1;
  hipStream_t s = reinterpret_cast<hipStream_t>(stream);
  const _Float16 *q = reinterpret_cast<const _Float16 *>(Q);
  const _Float16 *k = reinterpret_cast<const _Float16 *>(K);
  const _Float16 *v = reinterpret_cast<const _Float16 *>(V);
  _Float16 *o = reinterpret_cast<_Float16 *>(O);
  const int d_pad = ((d + 15) / 16) * 16;
  // 64-key tiles amortise the per-tile barriers best, but a short key range
  // wastes most of its last 64-key tile, and from d80 on the 64-key tile no
  // longer fits in registers.
  const bool shortKeys = skv <= 128;
  if (d_pad <= 16)
    return shortKeys ? launchMhaBsnd<16, 4, 32>(s, q, k, v, o, B, N, sq, skv, d, scale, kvBnsd)
                     : launchMhaBsnd<16, 4, 64>(s, q, k, v, o, B, N, sq, skv, d, scale, kvBnsd);
  if (d_pad <= 32)
    return shortKeys ? launchMhaBsnd<32, 4, 32>(s, q, k, v, o, B, N, sq, skv, d, scale, kvBnsd)
                     : launchMhaBsnd<32, 4, 64>(s, q, k, v, o, B, N, sq, skv, d, scale, kvBnsd);
  if (d_pad <= 48)
    return shortKeys ? launchMhaBsnd<48, 4, 32>(s, q, k, v, o, B, N, sq, skv, d, scale, kvBnsd)
                     : launchMhaBsnd<48, 4, 64>(s, q, k, v, o, B, N, sq, skv, d, scale, kvBnsd);
  if (d_pad <= 64)
    return shortKeys ? launchMhaBsnd<64, 4, 32>(s, q, k, v, o, B, N, sq, skv, d, scale, kvBnsd)
                     : launchMhaBsnd<64, 4, 64>(s, q, k, v, o, B, N, sq, skv, d, scale, kvBnsd);
  if (d_pad <= 80) return launchMhaBsnd<80, 4, 32>(s, q, k, v, o, B, N, sq, skv, d, scale, kvBnsd);
  if (d_pad <= 96) return launchMhaBsnd<96, 4, 32>(s, q, k, v, o, B, N, sq, skv, d, scale, kvBnsd);
  if (d_pad <= 128) return launchMhaBsnd<128, 4, 32>(s, q, k, v, o, B, N, sq, skv, d, scale, kvBnsd);
  return launchMhaBsnd<160, 8, 32>(s, q, k, v, o, B, N, sq, skv, d, scale, kvBnsd);
}

} // namespace

// Q [B,sq,N,d], K/V [B,skv,N,d], O [B,sq,N,d]; fp16. Returns 0 on success or
// when the output is empty (B, N, sq or d <= 0), -1 on a null pointer or a
// launch failure, and 1 without launching when skv, d, the scale or the
// alignment is outside what the kernel takes (the caller then runs
// hip_mha_flash_prefill or the decomposed path).
extern "C" int hip_mha_flash_prefill_bsnd(void *stream, const void *Q,
                                          const void *K, const void *V, void *O,
                                          int B, int N, int sq, int skv, int d,
                                          float scale) {
  return mhaFlashBsnd(stream, Q, K, V, O, B, N, sq, skv, d, scale, 0);
}

// The same kernel on K/V transposed to [B,N,skv,d], the layout
// hip_mha_flash_prefill takes; Q and O stay [B,sq,N,d]. For key ranges long
// enough that reading a head's keys from between the other heads' costs more
// than the two transposes. Same return values.
extern "C" int hip_mha_flash_prefill_bsnd_kv(void *stream, const void *Q,
                                             const void *K, const void *V,
                                             void *O, int B, int N, int sq,
                                             int skv, int d, float scale) {
  return mhaFlashBsnd(stream, Q, K, V, O, B, N, sq, skv, d, scale, 1);
}

namespace {

constexpr int kMhaEltThreads = 256;

__global__ void mha_add_bias_kernel(const _Float16 *__restrict__ src,
                                    const _Float16 *__restrict__ bias,
                                    _Float16 *__restrict__ dst, int64_t total,
                                    int hidden) {
  const int64_t stride = (int64_t)gridDim.x * blockDim.x;
  for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += stride)
    dst[i] = (_Float16)((float)src[i] + (float)bias[i % hidden]);
}

// grid.x covers sq*skv; grid.y strides over the B*N score matrices, since
// grid.y is capped at 65535.
__global__ void mha_key_padding_mask_f32_kernel(float *__restrict__ S,
                                                const int32_t *__restrict__ mask,
                                                int mask_rank, int64_t heads,
                                                int N, int sq, int skv,
                                                float fill) {
  const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t per_head = (int64_t)sq * skv;
  if (idx >= per_head)
    return;
  const int i = (int)(idx / skv);
  const int j = (int)(idx % skv);
  for (int64_t bn = blockIdx.y; bn < heads; bn += gridDim.y) {
    const int64_t b = bn / N;
    bool masked;
    if (mask_rank == 1)
      masked = j >= mask[b];
    else if (mask_rank == 2)
      masked = mask[b * skv + j] == 0;
    else
      masked = mask[(b * sq + i) * skv + j] == 0;
    // Additive, like ORT: mask_filter_value is a penalty on the score, not a
    // replacement. A score already at -inf (causal mask) stays there.
    if (masked)
      S[bn * per_head + idx] += fill;
  }
}

}  // namespace

extern "C" int hip_mha_add_bias(void *stream, const void *src, const void *bias,
                                void *dst, int64_t rows, int hidden) {
  if (rows <= 0 || hidden <= 0)
    return -1;
  const int64_t total = rows * hidden;
  int64_t blocks = (total + kMhaEltThreads - 1) / kMhaEltThreads;
  if (blocks > 65535)
    blocks = 65535;
  (void)hipGetLastError();
  mha_add_bias_kernel<<<(unsigned)blocks, kMhaEltThreads, 0,
                        reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<const _Float16 *>(src),
      reinterpret_cast<const _Float16 *>(bias),
      reinterpret_cast<_Float16 *>(dst), total, hidden);
  return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

extern "C" int hip_mha_key_padding_mask_f32(void *stream, void *S,
                                            const void *mask, int mask_rank,
                                            int B, int N, int sq, int skv,
                                            float fill) {
  if (mask_rank < 1 || mask_rank > 3 || B <= 0 || N <= 0 || sq <= 0 ||
      skv <= 0)
    return -1;
  const int64_t heads = (int64_t)B * N;
  const int64_t per_head = (int64_t)sq * skv;
  const int64_t blocks = (per_head + kMhaEltThreads - 1) / kMhaEltThreads;
  const unsigned grid_y = heads > 65535 ? 65535u : (unsigned)heads;
  (void)hipGetLastError();
  mha_key_padding_mask_f32_kernel<<<dim3((unsigned)blocks, grid_y),
                                    kMhaEltThreads, 0,
                                    reinterpret_cast<hipStream_t>(stream)>>>(
      reinterpret_cast<float *>(S), reinterpret_cast<const int32_t *>(mask),
      mask_rank, heads, N, sq, skv, fill);
  return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

namespace {

typedef _Float16 vfaHalf16 __attribute__((ext_vector_type(HIPDNN_WMMA_FRAG_ELEMS)));
typedef float vfaFloat8 __attribute__((ext_vector_type(8)));
typedef uint32_t vfaU32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ vfaHalf16 vfaLoadFrag(const _Float16 *p) {
  vfaHalf16 f;
  vfaU32x4 *d = reinterpret_cast<vfaU32x4 *>(&f);
#pragma unroll
  for (int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 8; ++i)
    d[i] = *reinterpret_cast<const vfaU32x4 *>(p + 8 * i);
  return f;
}

// Value held by the same lane of the other 16-lane half of the wave.
__device__ __forceinline__ uint32_t vfaXHalf(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true,
                                      false);
}
__device__ __forceinline__ float vfaXHalfF(float v) {
  return __builtin_bit_cast(float, vfaXHalf(__builtin_bit_cast(uint32_t, v)));
}

__device__ __forceinline__ void vfaWaveMinMax(int64_t &mn, int64_t &mx) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const int64_t a = __shfl_xor(mn, off, 32);
    const int64_t b = __shfl_xor(mx, off, 32);
    if (a < mn) mn = a;
    if (b > mx) mx = b;
  }
}

// K is laid out [H, C, D] and V as [H, D, C] (the fusion re-permutes the
// producing transposes so both are free). Those are the orders WMMA wants,
// so the LDS fill is a 16-byte copy instead of a 2-byte scatter.
//
// Both products are computed transposed: S^T = K Q^T and O^T = V^T P^T. The
// accumulator of the first then holds, per lane, the kv entries of one query
// row, which is the operand order the second needs: P stays in registers
// instead of making a round trip through LDS, and the softmax max/sum are one
// value per lane instead of eight.
template <int NW, int BKV, int D_PAD, int WPE>
__global__ __attribute__((amdgpu_flat_work_group_size(NW * 32, NW * 32)))
__attribute__((amdgpu_waves_per_eu(WPE)))
void scaled_masked_flash_attention_kernel(
    const _Float16 *__restrict__ Q, const _Float16 *__restrict__ K,
    const _Float16 *__restrict__ V, const int64_t *__restrict__ row_ids,
    int row_ids_len, const int64_t *__restrict__ col_ids, int col_ids_len,
    _Float16 *__restrict__ O, int R, int C, int D, float scale) {
#if !defined(__AMDGCN_WAVEFRONT_SIZE) || __AMDGCN_WAVEFRONT_SIZE == 32
  constexpr int BM = NW * 16;
  constexpr int D_TILES = D_PAD / 16;
  constexpr int N_TILES = BKV / 16;
  constexpr int THR = NW * 32;
  constexpr int K_STR = D_PAD + 8;
  constexpr int V_STR = BKV + 8;
  constexpr int DU = D_PAD / 8;
  constexpr int KU = BKV / 8;
  constexpr int CHUNK = 64;  // KV tiles whose id range is computed at once

  const int head = static_cast<int>(blockIdx.y);
  const int row0 = static_cast<int>(blockIdx.x) * BM;
  if (row0 >= R) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lid = tid & 31;
  const int lane = lid & 15;
  const int pair = lid >> 4;
  const int k_off = hipdnn_wmma_k_off(pair);

  __shared__ __align__(16) _Float16 K_lds[BKV][K_STR];
  __shared__ __align__(16) _Float16 V_lds[D_PAD][V_STR];
  __shared__ int64_t s_col_id[BKV];
  __shared__ int64_t s_kmin[CHUNK], s_kmax[CHUNK];
  __shared__ int64_t s_wmin[NW], s_wmax[NW];

  // exp(x * scale) == exp2(x * es). The row max is taken over unscaled scores,
  // so the scale must be positive: a negative one moves its sign into Q.
  const float es = fabsf(scale) * 1.44269504f;
  const _Float16 q_sign = static_cast<_Float16>(scale < 0.0f ? -1.0f : 1.0f);

  const _Float16 *Q_h = Q + static_cast<size_t>(head) * R * D;
  const _Float16 *K_h = K + static_cast<size_t>(head) * C * D;
  const _Float16 *V_h = V + static_cast<size_t>(head) * D * C;
  _Float16 *O_h = O + static_cast<size_t>(head) * R * D;

  // Every lane owns one query row; lanes l and l + 16 share it.
  const int qr = row0 + wid * 16 + lane;
  const int64_t rid =
      (qr < R) ? row_ids[row_ids_len == 1 ? 0 : qr] : INT64_MIN;
  vfaHalf16 Q_reg[D_TILES];
  {
    const _Float16 *q_row = Q_h + static_cast<size_t>(qr < R ? qr : 0) * D;
#pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
#pragma unroll
      for (int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS; ++i) {
        const int d = dt * 16 + k_off + i;
        Q_reg[dt][i] =
            (qr < R && d < D) ? q_row[d] * q_sign : static_cast<_Float16>(0);
      }
    }
  }

  int64_t q_min_id = (qr < R) ? rid : INT64_MAX;
  int64_t q_max_id = (qr < R) ? rid : INT64_MIN;
  vfaWaveMinMax(q_min_id, q_max_id);
  if (lid == 0) {
    s_wmin[wid] = q_min_id;
    s_wmax[wid] = q_max_id;
  }

  // Fast K/V fill for D == D_PAD - 8 with a full, 8-aligned KV tile. The
  // padding is constant, so it is zeroed once here and not rewritten.
  constexpr bool kFastShape = D_PAD == 80 && BKV == 64;
  constexpr int DF = D_PAD - 8;
  const bool fast_ok = kFastShape && D == DF && (C & 7) == 0;
  const bool vec_ok = ((C & 7) == 0) && ((D & 7) == 0);
  if (fast_ok) {
    const vfaU32x4 z = {0u, 0u, 0u, 0u};
    for (int i = tid * 8; i < BKV * K_STR; i += THR * 8)
      *reinterpret_cast<vfaU32x4 *>(&K_lds[0][0] + i) = z;
    for (int i = tid * 8; i < D_PAD * V_STR; i += THR * 8)
      *reinterpret_cast<vfaU32x4 *>(&V_lds[0][0] + i) = z;
  }
  __syncthreads();
#pragma unroll
  for (int w = 0; w < NW; ++w) {
    if (s_wmin[w] < q_min_id) q_min_id = s_wmin[w];
    if (s_wmax[w] > q_max_id) q_max_id = s_wmax[w];
  }

  float m_reg = -1e30f, l_reg = 0.0f;
  vfaFloat8 O_acc[D_TILES];
#pragma unroll
  for (int dt = 0; dt < D_TILES; ++dt)
    O_acc[dt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

  const int n_kv = (C + BKV - 1) / BKV;
  for (int kt = 0; kt < n_kv; ++kt) {
    const int kv0 = kt * BKV;
    const int slot = kt % CHUNK;
    if (slot == 0) {
      // Id ranges of the next CHUNK tiles, one wave per tile. Doing this per
      // tile costs a global round trip and a barrier in front of every tile.
      __syncthreads();
      for (int t = wid; t < CHUNK && kt + t < n_kv; t += NW) {
        int64_t mn = INT64_MAX, mx = INT64_MIN;
#pragma unroll
        for (int i = lid; i < BKV; i += 32) {
          const int c = (kt + t) * BKV + i;
          if (c < C) {
            const int64_t v = col_ids[col_ids_len == 1 ? 0 : c];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
          }
        }
        vfaWaveMinMax(mn, mx);
        if (lid == 0) {
          s_kmin[t] = mn;
          s_kmax[t] = mx;
        }
      }
      __syncthreads();
    }
    const int64_t k_min_id = s_kmin[slot];
    const int64_t k_max_id = s_kmax[slot];
    if (k_max_id < q_min_id || k_min_id > q_max_id) continue;

    const bool full_kv = (kv0 + BKV <= C);
    // No masking needed. Uniform over the workgroup, so branch on a scalar.
    const bool plain =
        __builtin_amdgcn_readfirstlane(static_cast<int>(
            full_kv && q_min_id == q_max_id && k_min_id == k_max_id &&
            q_min_id == k_min_id)) != 0;

    // Opaque copy of tid: LICM would otherwise keep every fill address in
    // registers across the whole loop, which is enough to spill.
    int ft = tid;
    __asm__ __volatile__("" : "+v"(ft));
    if (fast_ok && full_kv) {
      // Eight lanes cover 128 contiguous bytes; a pass covers GR rows and
      // passes differ by a constant offset (centred for the signed immediate).
      constexpr int GR = THR / 8;
      constexpr int KP = BKV / GR;
      constexpr int VP = (D_PAD + GR - 1) / GR;
      constexpr int KC = KP * GR / 2;
      const int fr = ft >> 3, fl = ft & 7;
      const _Float16 *kb = K_h + static_cast<size_t>(kv0) * D;
      const _Float16 *ka = kb + static_cast<uint32_t>((fr + KC) * DF + fl * 8);
      const _Float16 *va = V_h + kv0 + static_cast<uint32_t>(fr * C + fl * 8);
      const bool rest = ft < BKV;  // K columns 64..71
      vfaU32x4 kq[KP], vq[VP], kr;
#pragma unroll
      for (int i = 0; i < KP; ++i)
        kq[i] = *reinterpret_cast<const vfaU32x4 *>(ka + (i * GR - KC) * DF);
#pragma unroll
      for (int i = 0; i < VP; ++i)
        if (fr + i * GR < D)
          vq[i] = *reinterpret_cast<const vfaU32x4 *>(
              va + static_cast<size_t>(i * GR) * C);
      if (rest)
        kr = *reinterpret_cast<const vfaU32x4 *>(
            kb + static_cast<uint32_t>(ft * DF + 64));
#pragma unroll
      for (int i = 0; i < KP; ++i)
        *reinterpret_cast<vfaU32x4 *>(&K_lds[fr + i * GR][fl * 8]) = kq[i];
#pragma unroll
      for (int i = 0; i < VP; ++i)
        if (fr + i * GR < D)
          *reinterpret_cast<vfaU32x4 *>(&V_lds[fr + i * GR][fl * 8]) = vq[i];
      if (rest) *reinterpret_cast<vfaU32x4 *>(&K_lds[ft][DF - 8]) = kr;
    } else if (vec_ok) {
      for (int idx = ft; idx < BKV * DU; idx += THR) {
        const int kv = idx / DU, du = idx % DU, gc = kv0 + kv;
        vfaU32x4 v4 = {0u, 0u, 0u, 0u};
        if (gc < C && du < (D >> 3))
          v4 = *reinterpret_cast<const vfaU32x4 *>(
              K_h + static_cast<size_t>(gc) * D + du * 8);
        *reinterpret_cast<vfaU32x4 *>(&K_lds[kv][du * 8]) = v4;
      }
      for (int idx = ft; idx < D_PAD * KU; idx += THR) {
        const int d = idx / KU, ku = idx % KU, gc = kv0 + ku * 8;
        vfaU32x4 v4 = {0u, 0u, 0u, 0u};
        if (gc < C && d < D)
          v4 = *reinterpret_cast<const vfaU32x4 *>(
              V_h + static_cast<size_t>(d) * C + gc);
        *reinterpret_cast<vfaU32x4 *>(&V_lds[d][ku * 8]) = v4;
      }
    } else {
      // Generic path for shapes that are not multiples of 8.
      for (int idx = ft; idx < D_PAD * BKV; idx += THR) {
        const int d = idx / BKV, kv = idx % BKV, gc = kv0 + kv;
        const bool ok = d < D && gc < C;
        K_lds[kv][d] = ok ? K_h[static_cast<size_t>(gc) * D + d]
                          : static_cast<_Float16>(0);
        V_lds[d][kv] = ok ? V_h[static_cast<size_t>(d) * C + gc]
                          : static_cast<_Float16>(0);
      }
    }
    if (!plain && ft < BKV)
      s_col_id[ft] = (kv0 + ft < C)
                         ? col_ids[col_ids_len == 1 ? 0 : kv0 + ft]
                         : INT64_MAX;
    __syncthreads();

    // S^T = K Q^T: S_acc[nt][e] is the score of this lane's query row against
    // kv nt * 16 + hipdnn_wmma_acc_row(pair, e).
    vfaFloat8 S_acc[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt)
      S_acc[nt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
        const vfaHalf16 kf =
            vfaLoadFrag(&K_lds[nt * 16 + lane][dt * 16 + k_off]);
        S_acc[nt] = HIPDNN_WMMA_F32_16X16X16_F16(kf, Q_reg[dt], S_acc[nt]);
      }
    }

    if (!plain) {
#pragma unroll
      for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int col = nt * 16 + hipdnn_wmma_acc_row(pair, e);
          const int64_t cid = s_col_id[col];
          // Keeps the 32 id loads from being hoisted into 64 live registers.
          __asm__ __volatile__("" ::: "memory");
          if (kv0 + col >= C || cid != rid) S_acc[nt][e] = -1e30f;
        }
      }
    }

    float row_max = m_reg;
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt)
#pragma unroll
      for (int e = 0; e < 8; ++e) row_max = fmaxf(row_max, S_acc[nt][e]);
    row_max = fmaxf(row_max, vfaXHalfF(row_max));

    const float alpha = __builtin_amdgcn_exp2f((m_reg - row_max) * es);
    m_reg = row_max;
#pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) O_acc[dt] *= alpha;

    float row_sum = 0.0f;
    vfaHalf16 P[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
      for (int e = 0; e < 8; e += 2) {
        // Subtract before scaling: for a fully masked row both terms are
        // -1e30, and a fused multiply-add would leave its rounding residue
        // (~1e22) in the exponent.
        const float p0 =
            __builtin_amdgcn_exp2f((S_acc[nt][e] - row_max) * es);
        const float p1 =
            __builtin_amdgcn_exp2f((S_acc[nt][e + 1] - row_max) * es);
        row_sum += p0;
        row_sum += p1;
#if HIPDNN_WMMA_GFX12
        // Blocked accumulator rows: this half already owns its 8 kv entries.
        P[nt][e] = static_cast<_Float16>(p0);
        P[nt][e + 1] = static_cast<_Float16>(p1);
#else
        // Interleaved accumulator rows: this half owns kv 2e + pair, the other
        // half the rest. Swap packed pairs and interleave.
        typedef _Float16 vfaHalf2 __attribute__((ext_vector_type(2)));
        const vfaHalf2 own = {static_cast<_Float16>(p0),
                              static_cast<_Float16>(p1)};
        const uint32_t mine = __builtin_bit_cast(uint32_t, own);
        const uint32_t other = vfaXHalf(mine);
        uint32_t *dw = reinterpret_cast<uint32_t *>(&P[nt]);
        dw[e] = __builtin_amdgcn_perm(other, mine,
                                      pair ? 0x01000504u : 0x05040100u);
        dw[e + 1] = __builtin_amdgcn_perm(other, mine,
                                          pair ? 0x03020706u : 0x07060302u);
#endif
      }
    }
    l_reg = l_reg * alpha + (row_sum + vfaXHalfF(row_sum));

    // O^T += V^T P^T
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
      for (int dt = 0; dt < D_TILES; ++dt) {
        const vfaHalf16 vf =
            vfaLoadFrag(&V_lds[dt * 16 + lane][nt * 16 + k_off]);
        O_acc[dt] = HIPDNN_WMMA_F32_16X16X16_F16(vf, P[nt], O_acc[dt]);
      }
    }
    __syncthreads();
  }

  if (qr < R) {
    const float inv_l = 1.0f / fmaxf(l_reg, 1e-6f);
    _Float16 *o_row = O_h + static_cast<size_t>(qr) * D;
#pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int d = dt * 16 + hipdnn_wmma_acc_row(pair, e);
        if (d < D) o_row[d] = static_cast<_Float16>(O_acc[dt][e] * inv_l);
      }
    }
  }
#endif
}
template <int D_PAD>
static inline int launch_scaled_masked_fa(
    hipStream_t s, const _Float16 *Q, const _Float16 *Kt, const _Float16 *V,
    const int64_t *row_ids, int row_ids_len, const int64_t *col_ids,
    int col_ids_len, _Float16 *O, int H, int R, int C, int D, float scale) {
  constexpr int kNW = 8;
  constexpr int kBKV = 64;
  constexpr int kBM = kNW * 16;
  dim3 grid(static_cast<unsigned>((R + kBM - 1) / kBM),
            static_cast<unsigned>(H));
  (void)hipGetLastError();
  scaled_masked_flash_attention_kernel<kNW, kBKV, D_PAD, 2>
      <<<grid, kNW * 32, 0, s>>>(Q, Kt, V, row_ids, row_ids_len, col_ids,
                                 col_ids_len, O, R, C, D, scale);
  return (hipGetLastError() == hipSuccess) ? 0 : -1;
}

}  // namespace

extern "C" int hip_scaled_masked_flash_attention(
    void *stream, const void *Q, const void *Kt, const void *V,
    const int64_t *row_ids, int64_t row_ids_len, const int64_t *col_ids,
    int64_t col_ids_len, void *O, int64_t H, int64_t R, int64_t C, int64_t D,
    float scale) {
  if (!Q || !Kt || !V || !row_ids || !col_ids || !O) return -1;
  if (H <= 0 || R <= 0 || C <= 0 || D <= 0 || D > 128) return -1;
  if (scale == 0.0f) return -1;  // the mask needs a non-zero scale
  if ((row_ids_len != 1 && row_ids_len != R) ||
      (col_ids_len != 1 && col_ids_len != C))
    return -1;
  hipStream_t s = reinterpret_cast<hipStream_t>(stream);
  const _Float16 *q = reinterpret_cast<const _Float16 *>(Q);
  const _Float16 *kt = reinterpret_cast<const _Float16 *>(Kt);
  const _Float16 *v = reinterpret_cast<const _Float16 *>(V);
  _Float16 *o = reinterpret_cast<_Float16 *>(O);
  const int d_pad = ((static_cast<int>(D) + 15) / 16) * 16;
  switch (d_pad) {
  case 16:  return launch_scaled_masked_fa<16>(s, q, kt, v, row_ids, (int)row_ids_len, col_ids, (int)col_ids_len, o, (int)H, (int)R, (int)C, (int)D, scale);
  case 32:  return launch_scaled_masked_fa<32>(s, q, kt, v, row_ids, (int)row_ids_len, col_ids, (int)col_ids_len, o, (int)H, (int)R, (int)C, (int)D, scale);
  case 48:  return launch_scaled_masked_fa<48>(s, q, kt, v, row_ids, (int)row_ids_len, col_ids, (int)col_ids_len, o, (int)H, (int)R, (int)C, (int)D, scale);
  case 64:  return launch_scaled_masked_fa<64>(s, q, kt, v, row_ids, (int)row_ids_len, col_ids, (int)col_ids_len, o, (int)H, (int)R, (int)C, (int)D, scale);
  case 80:  return launch_scaled_masked_fa<80>(s, q, kt, v, row_ids, (int)row_ids_len, col_ids, (int)col_ids_len, o, (int)H, (int)R, (int)C, (int)D, scale);
  case 96:  return launch_scaled_masked_fa<96>(s, q, kt, v, row_ids, (int)row_ids_len, col_ids, (int)col_ids_len, o, (int)H, (int)R, (int)C, (int)D, scale);
  case 112: return launch_scaled_masked_fa<112>(s, q, kt, v, row_ids, (int)row_ids_len, col_ids, (int)col_ids_len, o, (int)H, (int)R, (int)C, (int)D, scale);
  case 128: return launch_scaled_masked_fa<128>(s, q, kt, v, row_ids, (int)row_ids_len, col_ids, (int)col_ids_len, o, (int)H, (int)R, (int)C, (int)D, scale);
  default:  return -1;
  }
}
