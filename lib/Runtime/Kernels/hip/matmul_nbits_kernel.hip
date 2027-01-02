/*
 * Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * MatMulNBits — Fused Dequant + MatMul for int4 packed weights (FP16)
 *
 * Public API (hip_matmul_nbits) — all tensors are ROW-MAJOR per ONNX convention:
 *        A      : FP16 row-major [batch, M, K]
 *        B      : uint4 packed [N, K/2]
 *        scales : FP16 [N, num_groups_k]
 *        zeros  : FP16 [N, num_groups_k]  (or NULL, default zp=8)
 *        output : FP16 row-major [batch, M, N]
 *
 * Internally auto-dispatched to one of four execution paths:
 *
 *   1. RDNA3 WMMA fast path (batch==1, K%32==0, M>=16):
 *      Transposes A/C to col-major internally, then uses WMMA intrinsics
 *      with double-buffered shared memory, grid swizzling, and inline-asm
 *      batched dequant. Requires gfx11xx/gfx12xx.
 *
 *   1a. Direct-B WMMA for 8..16 int4 rows (Section 2b-smallm-dense), ahead
 *      of 1 and 2: one weight read per 16-row tile, no LDS staging.
 *
 *   2. GEMV col-major path (batch==1, K%32==0, 1 < M < kWmmaMinM):
 *      Transposes A/C internally. K-parallel reduction GEMV with
 *      COL_MAJOR=true, autotuned (BLOCK_SIZE, TILE_N). One block per row,
 *      so an M-row call streams the weight M times -- see the GEMV-M
 *      autotune section for why that is the main cost in this range.
 *
 *   2b. M-blocked variant of 2, on by default, HIPDNN_EP_MATMUL_SMALLM=0 to
 *      disable: as 2 but with TILE_M>1, so one block covers several output
 *      rows and reads the weight once per tile of rows. The bits=8 GEMV has
 *      the same treatment behind HIPDNN_EP_MATMUL_SMALLM_I8.
 *
 *      For bits=4 this is only the fallback in the verify band: M in
 *      [2, HIPDNN_EP_MATMUL_DP4A_MAX_M] prefers the W4A8 integer-dot kernel
 *      (Section 1b-dp4a), which is M-blocked too and both reads the weight
 *      once and dequantizes it once per tile of rows. The float path here
 *      repeats the dequant per row, so it stays ALU-bound where the dp4a one
 *      is not.
 *
 *   3. GEMV row-major path (batch==1, K%32==0, M=1 or fallthrough):
 *      Direct row-major GEMV with uint8 zero points (no ZP conversion).
 *      M=1 decode skips path #2 entirely — row/col layouts are identical
 *      for a single row, avoiding 225 unnecessary ZP conversion kernels
 *      per Llama 8B inference.
 *
 *   4. Naive fallback (arbitrary alignment, batched):
 *      Per-element row-major kernel, uint8 zero points.
 *
 * When zero_points is NULL, dequantization uses the ONNX MatMulNBits
 * default zp = 2^(bits-1) (= 8 for bits=4) to match the CPU EP (MLAS).
 *
 * bits=3 (uint3) is a separate, custom exploratory path (see Sections
 * 1c/1d and 2d below) — NOT an ONNX MatMulNBits convention. Weights are
 * packed as a continuous per-row 3-bit bitstream (not nibble/byte aligned
 * like bits=4/8), giving ~25% less weight traffic than bits=4.
 * zero_points for bits=3 are plain (non-packed) uint8; default zp =
 * 2^(bits-1) = 4. Three paths, mirroring the bits=8 dispatch:
 *   1. WMMA fast path (M>=16, K%32==0, group_size%32==0 and >=32): the
 *      3-bit bitstream is decoded inline in the K-loop (no separate
 *      dequant buffer) — 8 values always pack into exactly 3 bytes
 *      (24 bits, no remainder), so every thread's per-K-step decode is a
 *      single 32-bit register with no cross-byte-boundary shifting. See
 *      Section 2d for the full alignment proof.
 *   2. GEMV (decode/small-M, block_size>=32 power of two, K%32==0):
 *      vectorized 96-bit (uint3) loads, 32 weights per transaction.
 *   3. Naive fallback: shapes meeting neither gate above.
 */

#include "hip_custom_kernels.h"
#include "hip_arch_compat.h"
#include "debug_log.h"
#if !defined(HIP_EP_DEVICE_ONLY)
// Offline autotune table. Only the lightweight lookup API is pulled in here;
// the flatbuffers dependency lives entirely in matmul_nbits_autotune.cpp.
#include "autotune/matmul_nbits/matmul_nbits_autotune.h"
#endif

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

/* -----------------------------------------------------------------------
 * Autotune config caches are in-process only.
 *
 * Each tuner (WMMA / GEMV int4 / int8 / dp4a) memoizes its winner in an
 * in-memory std::unordered_map for the lifetime of the process. There is no
 * disk persistence: the offline LUT (matmul_nbits_autotune) is the durable,
 * cross-process source of configs, so writing a per-shape tune cache to
 * %TEMP% was redundant (and rewrote the file on every newly seen shape). A
 * LUT miss still falls back to an on-device sweep, whose result lives only in
 * the in-process map.
 * ----------------------------------------------------------------------- */

/* =======================================================================
 * Section 1: Naive fallback kernel (row-major, any alignment, batched)
 * ======================================================================= */

#if !defined(HIP_EP_DEVICE_ONLY)
static constexpr int kBlockDim = 16;

__global__ void matmul_nbits_kernel(
    const __half* __restrict__ A,
    const uint8_t* __restrict__ B,
    const __half* __restrict__ scales,
    const uint8_t* __restrict__ zp,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int64_t M, int64_t N, int64_t K,
    int64_t block_size) {
  int64_t n = static_cast<int64_t>(blockIdx.x) * kBlockDim + threadIdx.x;
  int64_t m = static_cast<int64_t>(blockIdx.y) * kBlockDim + threadIdx.y;
  int64_t batch = blockIdx.z;

  if (m >= M || n >= N) return;

  int64_t k_blocks = (K + block_size - 1) / block_size;
  int64_t blob_size = block_size / 2;

  float acc = 0.0f;
  const __half* a_row = A + batch * M * K + m * K;
  // Packed 4-bit weight rows are [N, k_blocks, block_size/2] bytes. The row
  // stride must use k_blocks (= ceil(K/block_size)), NOT K/2: when K is not a
  // multiple of block_size the last block is padded, so the true row is
  // k_blocks*(block_size/2) bytes, which exceeds K/2. Using K/2 misaligns
  // every row n>0 by the padding delta and corrupts the output. When
  // K % block_size == 0 this equals K/2 (backward compatible). Verified
  // against the CPU reference for K=4304, block_size=32 (down_proj).
  const int64_t b_row_bytes = k_blocks * blob_size;
  const uint8_t* b_row = B + n * b_row_bytes;
  const __half* s_row = scales + n * k_blocks;

  for (int64_t blk = 0; blk < k_blocks; blk++) {
    float scale_val = static_cast<float>(s_row[blk]);
    float zp_val = (zp != nullptr)
                       ? static_cast<float>(zp[n * k_blocks + blk])
                       : 8.0f;

    int64_t k_start = blk * block_size;
    int64_t k_end = k_start + block_size;
    if (k_end > K) {
      k_end = K;
    }
    const uint8_t* b_block = b_row + blk * blob_size;

    for (int64_t k = k_start; k < k_end; k++) {
      int64_t in_blk = k - k_start;
      int64_t byte_off = in_blk / 2;
      int nibble = static_cast<int>(in_blk & 1);
      uint8_t packed = b_block[byte_off];
      float qval = (nibble == 0) ? static_cast<float>(packed & 0xF)
                                 : static_cast<float>(packed >> 4);

      acc += static_cast<float>(a_row[k]) * (qval - zp_val) * scale_val;
    }
  }

  if (bias) {
    acc += static_cast<float>(bias[n]);
  }
  output[batch * M * N + m * N + n] = static_cast<__half>(acc);
}

/* =======================================================================
 * Section 1a: Naive int8 fallback kernel (row-major, any alignment, batched)
 *
 * ONNX MatMulNBits with bits=8 layout (no nibble packing):
 *   B      : uint8 [N, K]                     (1 byte per weight)
 *   scales : fp16  [N, num_groups_k]
 *   zeros  : uint8 [N, num_groups_k]          (or NULL, default zp=128)
 *
 * Dequant per element:
 *   w_fp = (uint8_w - zp) * scale
 *
 * Each thread computes one C[m, n] across all batches via blockIdx.z.
 * Mirrors matmul_nbits_kernel (int4) so behaviour and debug shape are
 * symmetric; chosen as the first int8 path because it has no alignment
 * or shape constraints and immediately unblocks Qwen3.5-style models
 * that mix bits=4 and bits=8 in the same graph.
 * ======================================================================= */

__global__ void matmul_nbits_kernel_i8(
    const __half* __restrict__ A,
    const uint8_t* __restrict__ B,
    const __half* __restrict__ scales,
    const uint8_t* __restrict__ zp,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int64_t M, int64_t N, int64_t K,
    int64_t block_size) {
  int64_t n = static_cast<int64_t>(blockIdx.x) * kBlockDim + threadIdx.x;
  int64_t m = static_cast<int64_t>(blockIdx.y) * kBlockDim + threadIdx.y;
  int64_t batch = blockIdx.z;

  if (m >= M || n >= N) return;

  int64_t k_blocks = (K + block_size - 1) / block_size;

  float acc = 0.0f;
  const __half*  a_row = A + batch * M * K + m * K;
  const uint8_t* b_row = B + n * K;
  const __half*  s_row = scales + n * k_blocks;

  for (int64_t blk = 0; blk < k_blocks; blk++) {
    float scale_val = static_cast<float>(s_row[blk]);
    float zp_val    = (zp != nullptr)
                          ? static_cast<float>(zp[n * k_blocks + blk])
                          : 128.0f;

    int64_t k_start = blk * block_size;
    int64_t k_end   = k_start + block_size;
    if (k_end > K) k_end = K;
    const uint8_t* b_block = b_row + k_start;

    for (int64_t k = k_start; k < k_end; k++) {
      float qval = static_cast<float>(b_block[k - k_start]);
      acc += static_cast<float>(a_row[k]) * (qval - zp_val) * scale_val;
    }
  }

  if (bias) acc += static_cast<float>(bias[n]);
  output[batch * M * N + m * N + n] = static_cast<__half>(acc);
}
#endif // !defined(HIP_EP_DEVICE_ONLY)

/* =======================================================================
 * Section 1a-gemv: GEMV-style kernel for int8 weights (autotuned)
 *
 * Mirrors the int4 GEMV kernel below (Section 1b) but specialized for the
 * MatMulNBits bits=8 layout:
 *   B is uint8 [N, K] (one byte per weight, no nibble packing)
 *   default zp = 128 (= 2^(bits-1) per the ONNX MatMulNBits spec)
 *   no col-major / WMMA-compat path: int8 always runs row-major.
 *
 * Each threadblock computes TILE_N output elements for TILE_M rows, sharing
 * the loaded weight bytes across those rows. BLOCK_SIZE threads cooperate on
 * the K reduction via warp shuffle + shared mem (identical to int4 path).
 *
 * Key optimizations carried over from int4:
 *   - 16-byte main loop (uint4 = 128 bits): 16 weights per global txn
 *   - Load-compute separation: B loads issued before FMA compute
 *   - Factored dequant:  dot*scale - a_sum*zp*scale
 *     (for w=int8: same identity as nibble; saves the per-element zp
 *     subtract by hoisting it out of the K-inner loop -- ~30% fewer
 *     fp32 ops in the FMA tree)
 *   - Bit-shift group index (block_size is power-of-2; gated at dispatch)
 *   - TILE_M row blocking, so the weight is read once per tile of rows
 *     rather than once per row (see the GEMV-M-i8 autotune section)
 *
 * WHY TILE_M matters more here than it does for int4. A speculative verify
 * pass calls this with M = k+1 rows, and at TILE_M == 1 grid.y = M gives each
 * row its own threadblock streaming the whole weight: M times the traffic for
 * the same answer. Measured on a 622 MB int8 lm_head, M=1 -> M=8 costs
 * 4.10 -> 31.54 ms with M*W/t pinned at 152-158 GB/s at every M, which is the
 * signature of a kernel that is purely traffic-bound and reading per row.
 * int8 also has more headroom for the trade than int4 does: one byte-extract
 * plus one FMA per weight per row against int4's shift+mask+convert+FMA over
 * half the bytes, so blocking rows costs a quarter of the ALU per byte that
 * the same change costs on the nibble path.
 *
 * Constraint: requires block_size >= 16 (so a 16-element vector lies in one
 * group). The Qwen3.5 int8 ops use block_size=128, which satisfies this.
 * Smaller block_size falls back to the naive int8 kernel above.
 *
 * Launch: grid(ceil(N/TILE_N), ceil(M/TILE_M), batch), block(BLOCK_SIZE)
 * ======================================================================= */

// Occupancy target, which is really a register-budget request: the VGPR file is
// 1536 per SIMD in wave32, so N waves/SIMD caps a kernel at 1536/N registers.
//
// Left at the compiler's preferred 9 for TILE_M == 1, which fits in 166 with no
// scratch. For TILE_M > 1 it must be lowered, because the default heuristic
// picks 8 waves (a 192-register cap) and then spills the remainder: measured
// 1024-2264 bytes of scratch per lane, reloaded inside the K loop, which is what
// made every multi-row config 6-10x slower than the single-row one it was meant
// to beat. 6 waves gives 256, the wave32 architectural maximum, and is the
// correct trade for a kernel whose limit is memory latency rather than
// arithmetic: fewer, fatter waves that never touch scratch.
// A minimum alone does nothing here: asking for "at least 6" leaves the
// compiler free to reach 8, which it prefers, so the cap has to be a maximum.
//
// Shared by the int8 GEMV below and the int4 GEMV in section 1b, which have the
// same accumulator tile and the same reason to want it in registers.
#define GEMV_WAVES_MIN(TM) ((TM) > 1 ? 1 : 9)
#define GEMV_WAVES_MAX(TM) ((TM) > 1 ? 16 : 9)

template <int BLOCK_SIZE, int TILE_N, int TILE_M = 1>
__global__
__attribute__((amdgpu_waves_per_eu(GEMV_WAVES_MIN(TILE_M),
                                   GEMV_WAVES_MAX(TILE_M))))
void matmul_nbits_gemv_kernel_i8(
    const __half* __restrict__ A,
    const uint8_t* __restrict__ B,
    const __half* __restrict__ scales,
    const uint8_t* __restrict__ zp,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int64_t M, int64_t N, int64_t K,
    int64_t block_size)
{
    const int64_t n_base = static_cast<int64_t>(blockIdx.x) * TILE_N;
    const int64_t m0     = static_cast<int64_t>(blockIdx.y) * TILE_M;
    const int64_t batch  = blockIdx.z;
    const int tid        = threadIdx.x;

    if (m0 >= M) return;

    // Rows owned by this block. TILE_M == 1 collapses every TILE_M-dependent
    // construct below to exactly the pre-existing single-row code.
    const int rows = (TILE_M == 1)
                       ? 1
                       : static_cast<int>((M - m0) < TILE_M ? (M - m0) : TILE_M);

    const int64_t k_blocks = (K + block_size - 1) / block_size;
    const int     bs_shift = __builtin_ctzll(
                                 static_cast<unsigned long long>(block_size));

    // Row-major A only (no COL_MAJOR variant -- int8 has no WMMA path).
    const __half* a_base   = A + batch * M * K + m0 * K;

    // Per-tile-N column pointers (clamped to N-1 for OOB lanes; the
    // out-of-bounds tile guards in the writeback skip those results).
    //
    // Held in registers at TILE_M == 1 exactly as they always were. At
    // TILE_M > 1 they cost 6 dwords per column that partial[][] needs more, so
    // they are recomputed from the tile base instead -- the same trade the int4
    // M-blocked path makes, and for the same reason: every entry is affine in
    // tn, so it is two multiplies against a tile that would otherwise spill.
    constexpr int NADDR = (TILE_M == 1) ? TILE_N : 1;
    [[maybe_unused]] const uint8_t* b_base_arr[NADDR];
    [[maybe_unused]] const __half*  s_rows[NADDR];
    [[maybe_unused]] int64_t        n_idx[NADDR];
    if constexpr (TILE_M == 1) {
#pragma unroll
        for (int tn = 0; tn < NADDR; tn++) {
            int64_t n  = n_base + tn;
            int64_t sn = (n < N) ? n : 0;
            n_idx[tn]  = sn;
            b_base_arr[tn] = B + sn * K;
            s_rows[tn] = scales + sn * k_blocks;
        }
    }

    // Column offset inside the tile, clamped so an out-of-range column aliases
    // the tile's first column. Which in-bounds column it reads is irrelevant:
    // the writeback drops those lanes.
    auto col_off = [&](int tn) __attribute__((always_inline)) -> int64_t {
        return (n_base + tn < N) ? tn : 0;
    };
    auto b_ptr = [&](int tn) __attribute__((always_inline)) -> const uint8_t* {
        if constexpr (TILE_M == 1) return b_base_arr[tn];
        else return B + (n_base + col_off(tn)) * K;
    };
    auto s_ptr = [&](int tn) __attribute__((always_inline)) -> const __half* {
        if constexpr (TILE_M == 1) return s_rows[tn];
        else return scales + (n_base + col_off(tn)) * k_blocks;
    };
    auto zp_row = [&](int tn) __attribute__((always_inline)) -> int64_t {
        if constexpr (TILE_M == 1) return n_idx[tn];
        else return n_base + col_off(tn);
    };
    auto read_a = [&](int tm, int64_t k) __attribute__((always_inline)) -> float {
        return static_cast<float>(a_base[static_cast<int64_t>(tm) * K + k]);
    };

    float partial[TILE_M][TILE_N];
#pragma unroll
    for (int tm = 0; tm < TILE_M; tm++)
#pragma unroll
        for (int tn = 0; tn < TILE_N; tn++)
            partial[tm][tn] = 0.0f;

    const bool has_zp = (zp != nullptr);

    // ---- Phase 1: 16-byte (128-bit / uint4) vectorized main loop ----
    // 16 weights per global memory transaction; matches the 16-nibble loop
    // in the int4 kernel but at twice the bytes-per-iter (since each
    // weight is now a full byte).
    const int64_t num_u128 = K / 16;
    for (int64_t idx = static_cast<int64_t>(tid); idx < num_u128;
         idx += static_cast<int64_t>(BLOCK_SIZE)) {
        const int64_t k16 = idx * 16;

        // 16-byte chunks lie in one group iff block_size >= 16 (precondition).
        const int64_t grp = k16 >> bs_shift;

        // 16-byte (uint4) loads from each of TILE_N B columns, consumed by
        // every row this block owns. That reuse is the point of TILE_M > 1.
        uint4 b_pk[TILE_N];
        float sv[TILE_N];
#pragma unroll
        for (int tn = 0; tn < TILE_N; tn++) {
            b_pk[tn] = *reinterpret_cast<const uint4*>(&b_ptr(tn)[k16]);
            sv[tn]   = static_cast<float>(s_ptr(tn)[grp]);
        }
        // Hoisting the zero point costs TILE_N registers, which is only worth
        // it when there are rows to amortise it over; at TILE_M == 1 it stays
        // inside the tn loop so the decode path's register pressure is
        // unchanged.
        float zv_h[TILE_M > 1 ? TILE_N : 1];
        if (TILE_M > 1 && has_zp) {
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++)
                zv_h[tn] = static_cast<float>(zp[zp_row(tn) * k_blocks + grp]);
        }

        if constexpr (TILE_M == 1) {
            // Single row: the 16-wide A window is live once, so keep the
            // original shape. This is the decode path and its codegen is tuned.
            float a_vals[16];
            float a_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; i++) {
                a_vals[i] = read_a(0, k16 + i);
                a_sum += a_vals[i];
            }

#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++) {
                // Decode 16 uint8 weights from the four 32-bit lanes of the
                // uint4 vector. Each uint32 holds 4 bytes (little-endian).
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; i++)
                    dot += a_vals[i] *
                           static_cast<float>((b_pk[tn].x >> (i * 8)) & 0xFFu);
#pragma unroll
                for (int i = 0; i < 4; i++)
                    dot += a_vals[4 + i] *
                           static_cast<float>((b_pk[tn].y >> (i * 8)) & 0xFFu);
#pragma unroll
                for (int i = 0; i < 4; i++)
                    dot += a_vals[8 + i] *
                           static_cast<float>((b_pk[tn].z >> (i * 8)) & 0xFFu);
#pragma unroll
                for (int i = 0; i < 4; i++)
                    dot += a_vals[12 + i] *
                           static_cast<float>((b_pk[tn].w >> (i * 8)) & 0xFFu);

                if (has_zp) {
                    float zv = static_cast<float>(
                                   zp[n_idx[tn] * k_blocks + grp]);
                    partial[0][tn] += dot * sv[tn] - a_sum * zv * sv[tn];
                } else {
                    // ONNX MatMulNBits default zp for bits=8 is 2^(bits-1).
                    partial[0][tn] += dot * sv[tn] - a_sum * 128.0f * sv[tn];
                }
            }
        } else {
            // Several rows: quarter the 16-wide group so the unrolled row loop
            // holds one 4-wide A window rather than TILE_M copies of a 16-wide
            // one, and so each quarter lines up with one uint32 lane of b_pk.
            //
            // The row loop must stay a compile-time unroll -- a data-dependent
            // exit on `rows` makes the trip count dynamic, partial[tm][tn] gets
            // a runtime index, and the whole accumulator tile lands in scratch.
            // That, not a register shortfall, is what made the int4 version of
            // this path 6-10x slower before it was predicated instead. Rows
            // beyond `rows` are computed against a clamped A row and dropped at
            // the store: wasted FMAs against an already-loaded weight, which is
            // the cheap half of this kernel.
#pragma unroll
            for (int tm = 0; tm < TILE_M; tm++) {
                const int tm_r = (tm < rows) ? tm : 0;

                float acc[TILE_N];
#pragma unroll
                for (int tn = 0; tn < TILE_N; tn++) acc[tn] = 0.0f;
                float a_sum = 0.0f;

#pragma unroll
                for (int q = 0; q < 4; q++) {
                    float a4[4];
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        a4[i] = read_a(tm_r, k16 + q * 4 + i);
                        a_sum += a4[i];
                    }
#pragma unroll
                    for (int tn = 0; tn < TILE_N; tn++) {
                        const uint32_t w = (q == 0)   ? b_pk[tn].x
                                           : (q == 1) ? b_pk[tn].y
                                           : (q == 2) ? b_pk[tn].z
                                                      : b_pk[tn].w;
#pragma unroll
                        for (int i = 0; i < 4; i++)
                            acc[tn] = __fmaf_rn(
                                a4[i],
                                static_cast<float>((w >> (i * 8)) & 0xFFu),
                                acc[tn]);
                    }
                }

#pragma unroll
                for (int tn = 0; tn < TILE_N; tn++) {
                    const float zv = has_zp ? zv_h[tn] : 128.0f;
                    partial[tm][tn] += (acc[tn] - a_sum * zv) * sv[tn];
                }
            }
        }
    }

    // ---- Phase 2: 8-byte (uint2 / 64-bit) middle loop (K%16 remainder) ----
    {
        const int64_t k_after_p1 = num_u128 * 16;
        const int64_t num_u64_m  = (K - k_after_p1) / 8;
        for (int64_t idx2 = static_cast<int64_t>(tid); idx2 < num_u64_m;
             idx2 += static_cast<int64_t>(BLOCK_SIZE)) {
            const int64_t k8 = k_after_p1 + idx2 * 8;
            const int64_t grp = k8 >> bs_shift;

            // Only runs when K % 16 != 0, so it shares the function's register
            // budget but can never be its peak: an 8-wide A window per row is
            // narrow enough to leave the phase-1 tile shape unconstrained.
#pragma unroll
            for (int tm = 0; tm < TILE_M; tm++) {
                const int tm_r = (TILE_M == 1 || tm < rows) ? tm : 0;

                float a_vals[8];
                float a_sum = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    a_vals[i] = read_a(tm_r, k8 + i);
                    a_sum += a_vals[i];
                }

#pragma unroll
                for (int tn = 0; tn < TILE_N; tn++) {
                    float sv = static_cast<float>(s_ptr(tn)[grp]);
                    uint2 packed = *reinterpret_cast<const uint2*>(
                                        &b_ptr(tn)[k8]);

                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; i++)
                        dot += a_vals[i] *
                               static_cast<float>((packed.x >> (i * 8)) & 0xFFu);
#pragma unroll
                    for (int i = 0; i < 4; i++)
                        dot += a_vals[4 + i] *
                               static_cast<float>((packed.y >> (i * 8)) & 0xFFu);

                    if (has_zp) {
                        float zv = static_cast<float>(
                                       zp[zp_row(tn) * k_blocks + grp]);
                        partial[tm][tn] += dot * sv - a_sum * zv * sv;
                    } else {
                        partial[tm][tn] += dot * sv - a_sum * 128.0f * sv;
                    }
                }
            }
        }
    }

    // ---- Phase 3: scalar tail (K%8 remainder) ----
    {
        const int64_t k_tail = (K / 8) * 8;
        for (int64_t k = k_tail + static_cast<int64_t>(tid);
             k < K; k += static_cast<int64_t>(BLOCK_SIZE)) {
            const int64_t grp = k >> bs_shift;

#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++) {
                float sv = static_cast<float>(s_ptr(tn)[grp]);
                float zv = has_zp
                              ? static_cast<float>(
                                    zp[zp_row(tn) * k_blocks + grp])
                              : 128.0f;
                float qval = static_cast<float>(b_ptr(tn)[k]);
#pragma unroll
                for (int tm = 0; tm < TILE_M; tm++) {
                    const int tm_r = (TILE_M == 1 || tm < rows) ? tm : 0;
                    partial[tm][tn] += read_a(tm_r, k) * (qval - zv) * sv;
                }
            }
        }
    }

    // --- Reduction: warp shuffle then shared memory (mirrors int4 path) ---
    const int wave_size = __builtin_amdgcn_wavefrontsize();
    const int warp_id   = tid / wave_size;
    const int lane_id   = tid % wave_size;
    const int num_warps = BLOCK_SIZE / wave_size;

#pragma unroll
    for (int tm = 0; tm < TILE_M; tm++) {
#pragma unroll
        for (int tn = 0; tn < TILE_N; tn++) {
            for (int offset = wave_size >> 1; offset > 0; offset >>= 1)
                partial[tm][tn] += __shfl_down(partial[tm][tn], offset);
        }
    }

    constexpr int MAX_WARPS = BLOCK_SIZE / 32;
    __shared__ float warp_sums[TILE_M * TILE_N * MAX_WARPS];

    if (lane_id == 0) {
#pragma unroll
        for (int tm = 0; tm < TILE_M; tm++)
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++)
                warp_sums[(tm * TILE_N + tn) * MAX_WARPS + warp_id] =
                    partial[tm][tn];
    }
    __syncthreads();

    if (warp_id == 0) {
#pragma unroll
        for (int tm = 0; tm < TILE_M; tm++) {
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++) {
                float val =
                    (lane_id < num_warps)
                        ? warp_sums[(tm * TILE_N + tn) * MAX_WARPS + lane_id]
                        : 0.0f;
                for (int offset = wave_size >> 1; offset > 0; offset >>= 1)
                    val += __shfl_down(val, offset);

                if (lane_id == 0) {
                    if (TILE_M > 1 && tm >= rows) continue;
                    int64_t n = n_base + tn;
                    if (n < N) {
                        if (bias)
                            val += static_cast<float>(bias[n]);
                        output[batch * M * N + (m0 + tm) * N + n] =
                            static_cast<__half>(val);
                    }
                }
            }
        }
    }
}

/* =======================================================================
 * Section 1b: GEMV-style kernel for small M (autotuned, vectorized)
 *
 * Template parameters:
 *   BLOCK_SIZE - threads per block (K-reduction parallelism)
 *   TILE_N     - N columns per block (1..16, amortizes A loads)
 *
 * When M is small (e.g. M=1 decode token), each threadblock computes
 * TILE_N output elements sharing the same A row load, with BLOCK_SIZE
 * threads cooperating on the K reduction via warp shuffle + shared mem.
 *
 * Key optimizations:
 *   - 32-nibble main loop: uint4 (128-bit) B load → 32 nibbles per txn,
 *     with uint2 (16-nibble) and uint32 (8-nibble) remainder phases
 *   - Load-compute separation: all B loads issued before FMA compute
 *   - Explicit __fmaf_rn intrinsics for dot product accumulation
 *   - Factored dequant:  (dot - a_sum*zp) * scale  (saves ~40% FLOPs)
 *   - Bit-shift group index (block_size is always power-of-2)
 *   - TILE_N up to 16; wider tiles are register-bound (see kGemvConfigs)
 *   - Compile-time WARP_SIZE=32 for RDNA 3 dead-code elimination
 *     (runtime __builtin_amdgcn_wavefrontsize() caused 13% regression)
 *   - Single-warp fast path: BLOCK_SIZE=32 uses shuffle-only reduction
 *     (no LDS sync needed)
 *
 * At runtime, an autotune pass benchmarks all 29 (BLOCK_SIZE, TILE_N)
 * combinations on the first call for each problem shape and caches the
 * fastest configuration for subsequent calls.
 * BLOCK_SIZE ∈ {32,64,128,256,512,1024}, TILE_N ∈ {1,2,4,8,16}.
 * BS=32 configs use single-warp shuffle-only reduction (no LDS).
 * See kGemvConfigs for why TILE_N stops at 16.
 *
 * Launch: grid(ceil(N/TILE_N), M, batch), block(BLOCK_SIZE)
 * ======================================================================= */

// GEMV_WAVES_MIN/MAX are defined next to the int8 GEMV in section 1a-gemv;
// both kernels hold the same partial[TILE_M][TILE_N] accumulator and want the
// same register budget for it.
//
// Except TILE_N = 16 at TILE_M = 1. Its ~166 registers are what "9 waves"
// means on gfx1151's 1536-entry file only; on the 1024-entry file of the
// gfx11-generic product binary 9 waves is 112, and the tile spilled 184 B
// (row-major) / 208 B (col-major) per lane under ROCm 7.14 and 192 / 204 B
// under 7.16. Asking for the registers gives 6 waves there and still 9 on
// gfx1151.
#define GEMV4_WAVES_MIN(TN, TM)                                                \
  ((TM) == 1 && (TN) > 8 ? HIPDNN_WAVES_FOR_VGPRS(168) : GEMV_WAVES_MIN(TM))
#define GEMV4_WAVES_MAX(TN, TM)                                                \
  ((TM) == 1 && (TN) > 8 ? HIPDNN_WAVES_FOR_VGPRS(168) : GEMV_WAVES_MAX(TM))

// On a 1536-VGPR target (a gfx1151 build) TILE_N = 16 at TILE_M = 1 keeps the
// col-major code it had before #1240: the single A index in read_a below,
// and M == 1 without zero points stays on the col-major kernel (see
// launchGemvConfig). The tile uses 168 of the 170 registers its 9 waves leave
// there. The per-group A row pointer adds two spilled registers, and storing
// a just-loaded register to scratch puts an s_waitcnt vmcnt(0) into the K loop,
// so the 16 B columns are no longer consumed as they arrive; the row-major
// kernel waits for all its loads at once as well. On gfx1151 both were 8-13%
// slower than the old code at the LUT's 64-thread TILE_N = 16 decode points
// (K 5120 x N 17408 / 17920 and the transposed shapes, DRAM-bound). On the
// 1024-VGPR file of the product binary the row-major kernel is the faster one
// at TILE_N = 16 (col-major 4-62% slower) and the new A index is what removed
// the per-element 64-bit multiplies, so nothing changes there.
#define GEMV4_KEEP_COL_TN16(TN, TM)                                            \
  ((TM) == 1 && (TN) > 8 && HIPDNN_VGPRS_PER_SIMD >= 1536)

// The M-blocked TILE_M = 8, TILE_N = 2 tile, the lookup-mode pick for
// M = 5..7, keeps the single A index on a 1536-VGPR target as well. There the
// per-group row pointer lets the compiler take it from 167 VGPRs (9 waves) to
// 107 (12 waves), and at M = 6 it ran 0.78-1.31x the original's time on
// gfx1151 depending on the shape (1.24x and 1.31x on the Llama-3.1 FFN with
// zero points). On the 1024-VGPR file the old index spilled the tile (584
// B/lane with the current SDK), so the product binary keeps the new one.
#define GEMV4_KEEP_OLD_A_TM8(TN, TM)                                           \
  ((TM) == 8 && (TN) == 2 && HIPDNN_VGPRS_PER_SIMD >= 1536)

template <int BLOCK_SIZE, int TILE_N, bool COL_MAJOR = false, int TILE_M = 1,
          bool PACKED_ZP = false>
static __device__ __forceinline__ void matmul_nbits_gemv_device(
    const __half* __restrict__ A,
    const uint8_t* __restrict__ B,
    const __half* __restrict__ scales,
    const uint8_t* __restrict__ zp,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int64_t M, int64_t N, int64_t K,
    int64_t block_size)
{
    const int64_t n_base = static_cast<int64_t>(blockIdx.x) * TILE_N;
    const int64_t m0     = static_cast<int64_t>(blockIdx.y) * TILE_M;
    const int64_t batch  = COL_MAJOR ? 0 : blockIdx.z;
    const int tid        = threadIdx.x;

    if (m0 >= M) return;

    // Rows owned by this block. TILE_M == 1 collapses every TILE_M-dependent
    // construct below to exactly the pre-existing single-row code.
    const int rows = (TILE_M == 1)
                       ? 1
                       : static_cast<int>((M - m0) < TILE_M ? (M - m0) : TILE_M);

    const int64_t k_blocks = (K + block_size - 1) / block_size;
    const int     bs_shift = __builtin_ctzll(
                                 static_cast<unsigned long long>(block_size));

    const __half* a_base;
    int64_t       a_stride;  // step between consecutive k
    int64_t       a_mstep;   // step between consecutive rows
    if constexpr (COL_MAJOR) {
        a_base   = A + m0;
        a_stride = M;
        a_mstep  = 1;
    } else {
        a_base   = A + batch * M * K + m0 * K;
        a_stride = 1;
        a_mstep  = K;
    }

    [[maybe_unused]] const __half* zp_fp16 =
        COL_MAJOR ? reinterpret_cast<const __half*>(zp) : nullptr;

    // Packed 4-bit weight rows are [N, k_blocks, block_size/2] bytes. The row
    // stride must use k_blocks (= ceil(K/block_size)), NOT K/2: when K is not a
    // multiple of block_size the last block is padded, so the true row is
    // k_blocks*(block_size/2) bytes, which exceeds K/2. Using K/2 misaligns
    // every row n>0 by the padding delta and corrupts the output. When
    // K % block_size == 0 this equals K/2 (backward compatible).
    const int64_t b_row_stride = k_blocks * (block_size / 2);

    // Per-column addressing. At TILE_M == 1 it is held in registers exactly as
    // it always was; at TILE_M > 1 it is recomputed from the tile base instead.
    //
    // WHY the split: the three arrays below cost 6 dwords per column (96 at
    // TILE_N=16, over a third of the 256-VGPR file) and every entry is affine in
    // tn, so holding them is a pure trade of registers for two multiplies. At
    // TILE_M == 1 that trade is right and the decode configs are tuned around
    // it. At TILE_M > 1 the registers are needed for partial[][] and the tile
    // spills without them, which is what made the first attempt at this path
    // 5-12x slower than the code it replaced.
    constexpr int NADDR = (TILE_M == 1) ? TILE_N : 1;
    [[maybe_unused]] const uint8_t* b_base_arr[NADDR];
    [[maybe_unused]] const __half*  s_rows[NADDR];
    [[maybe_unused]] int64_t        n_idx[NADDR];
    if constexpr (TILE_M == 1) {
#pragma unroll
        for (int tn = 0; tn < NADDR; tn++) {
            int64_t n  = n_base + tn;
            int64_t sn = (n < N) ? n : 0;
            n_idx[tn]  = sn;
            b_base_arr[tn] = B + sn * b_row_stride;
            s_rows[tn] = scales + sn * k_blocks;
        }
    }

    // Column offset inside the tile, clamped so an out-of-range column aliases
    // the tile's first column (n_base < N always, since grid.x covers N). Which
    // in-bounds column it reads is irrelevant: `store` drops those lanes.
    auto col_off = [&](int tn) __attribute__((always_inline)) -> int64_t {
        return (n_base + tn < N) ? tn : 0;
    };
    auto b_ptr = [&](int tn) __attribute__((always_inline)) -> const uint8_t* {
        if constexpr (TILE_M == 1) return b_base_arr[tn];
        else return B + (n_base + col_off(tn)) * b_row_stride;
    };
    auto s_ptr = [&](int tn) __attribute__((always_inline)) -> const __half* {
        if constexpr (TILE_M == 1) return s_rows[tn];
        else return scales + (n_base + col_off(tn)) * k_blocks;
    };
    auto zp_row = [&](int tn) __attribute__((always_inline)) -> int64_t {
        if constexpr (TILE_M == 1) return n_idx[tn];
        else return n_base + col_off(tn);
    };

    float partial[TILE_M][TILE_N];
#pragma unroll
    for (int tm = 0; tm < TILE_M; tm++)
#pragma unroll
        for (int tn = 0; tn < TILE_N; tn++)
            partial[tm][tn] = 0.0f;

    const bool has_zp = (zp != nullptr);

    // Helper: read zero-point for (n_idx, grp) — FP16 when COL_MAJOR, packed
    // 4-bit nibble when PACKED_ZP, or unpacked uint8 byte otherwise.
    auto read_zp = [&](int64_t nidx, int64_t grp) __attribute__((always_inline)) -> float {
        if constexpr (COL_MAJOR)
            return static_cast<float>(zp_fp16[nidx * k_blocks + grp]);
        else if constexpr (PACKED_ZP) {
            const int64_t flat = nidx * k_blocks + grp;
            return static_cast<float>((zp[flat >> 1] >> ((flat & 1) * 4)) & 0xF);
        } else
            return static_cast<float>(zp[nidx * k_blocks + grp]);
    };

    // Helper: read A element for row `tm` of this block at K position
    // k_lane + k_const: k_lane is the thread's position, k_const the
    // compile-time offset inside the unrolled group. The row pointer is built
    // from k_lane alone and shared by the whole group; only k_const * a_stride
    // is added per element, which is a constant (row-major) or a uniform value
    // (col-major, stride M). Written as one index (k_lane + k_const) * a_stride
    // the compiler has to prove the 32-bit sum cannot wrap to split it back:
    // ROCm 7.14 did, 7.16 does not, and emits a sign extension, two
    // v_mul_lo_u32, a v_mad_u64_u32 and a 64-bit shift per element. At
    // TILE_M > 1 the extra live values also pushed the tile into scratch
    // (100-584 bytes per lane, 2-4x slower).
    auto read_a = [&](int tm, int k_lane, int k_const) __attribute__((always_inline)) -> float {
        if constexpr (COL_MAJOR && (GEMV4_KEEP_COL_TN16(TILE_N, TILE_M) ||
                                    GEMV4_KEEP_OLD_A_TM8(TILE_N, TILE_M))) {
            return static_cast<float>(
                a_base[tm * a_mstep + static_cast<int64_t>(k_lane + k_const) * a_stride]);
        } else {
            const __half* row = a_base + tm * a_mstep +
                                static_cast<int64_t>(k_lane) * a_stride;
            return static_cast<float>(row[static_cast<int64_t>(k_const) * a_stride]);
        }
    };

    // ---- Phase 1: 32-nibble (128-bit) vectorized main loop ----
    // Use int for loop vars — K <= 32768, idx <= K/32 = 1024, fits 32-bit.
    // uint4 (128-bit) loads process 32 nibbles (one full block_size=32 group).
    //
    // NOTE: K-loop unroll x2 was tried (processing two K-groups per iteration
    // to overlap B loads) but regressed performance by ~5% due to doubled
    // register pressure causing spilling on RDNA 3. Reverted to single-group.
    const int num_u128 = static_cast<int>(K / 32);
    for (int idx = tid; idx < num_u128; idx += BLOCK_SIZE) {
        const int k32 = idx * 32;
        const int grp = k32 >> bs_shift;

        // B, its scales and its zero points are loaded once here and consumed by
        // every row this block owns. That reuse is the entire purpose of
        // TILE_M > 1: the packed weight is by far the dominant traffic, and one
        // threadblock per row streams all of it once per row.
        uint4   b_pk[TILE_N];
        float   sv[TILE_N];
#pragma unroll
        for (int tn = 0; tn < TILE_N; tn++) {
            b_pk[tn] = *reinterpret_cast<const uint4*>(
                            &b_ptr(tn)[idx * 16]);
            sv[tn]   = static_cast<float>(s_ptr(tn)[grp]);
        }
        // Hoisting the zero point costs TILE_N registers, which is only worth it
        // when there are rows to amortise it over; at TILE_M == 1 it stays where
        // it was, inside the tn loop, so register pressure is unchanged for the
        // wide-TILE_N decode configs.
        float zv_h[TILE_M > 1 ? TILE_N : 1];
        if (TILE_M > 1 && has_zp) {
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++)
                zv_h[tn] = read_zp(zp_row(tn), grp);
        }

        if constexpr (TILE_M == 1) {
            // Single row: the 32-wide A window is live once, so keep the
            // original shape. This is the decode path and its codegen is tuned.
            float a_vals[32];
            float a_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; i++) {
                a_vals[i] = read_a(0, k32, i);
                a_sum += a_vals[i];
            }
            const float a_sum_x_default_zp = a_sum * 8.0f;

#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++) {
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; i++)
                    dot = __fmaf_rn(a_vals[i],
                           static_cast<float>((b_pk[tn].x >> (i * 4)) & 0xF), dot);
#pragma unroll
                for (int i = 0; i < 8; i++)
                    dot = __fmaf_rn(a_vals[8 + i],
                           static_cast<float>((b_pk[tn].y >> (i * 4)) & 0xF), dot);
#pragma unroll
                for (int i = 0; i < 8; i++)
                    dot = __fmaf_rn(a_vals[16 + i],
                           static_cast<float>((b_pk[tn].z >> (i * 4)) & 0xF), dot);
#pragma unroll
                for (int i = 0; i < 8; i++)
                    dot = __fmaf_rn(a_vals[24 + i],
                           static_cast<float>((b_pk[tn].w >> (i * 4)) & 0xF), dot);

                if (has_zp) {
                    partial[0][tn] += (dot - a_sum * read_zp(zp_row(tn), grp))
                                      * sv[tn];
                } else {
                    partial[0][tn] += (dot - a_sum_x_default_zp) * sv[tn];
                }
            }
        } else {
            // Several rows: quarter the 32-wide group, dequantize each quarter of
            // B once, then apply it to every row.
            //
            // Two things force this shape. First, the row loop must stay a
            // compile-time unroll: a data-dependent `break` on `rows` makes the
            // trip count dynamic, and then raw[tm][tn] has a runtime index and
            // cannot live in registers at all -- the whole tile lands in scratch.
            // That, not a register shortfall, is what made this path 6-10x slower
            // than the single-row one. Out-of-range rows are computed against a
            // clamped A row and dropped by `store`: wasted arithmetic, no spill.
            //
            // Second, quartering caps the A window at 8 values and ends its live
            // range inside each quarter, so the unrolled row loop stops holding
            // TILE_M copies of it -- 128 dwords at TILE_M=4, half the register
            // file. The per-row accumulator acc[] is reused the same way.
            //
            // Hoisting the nibble unpack out of the row loop was tried here, so
            // each weight is dequantized once per tile instead of once per row
            // (bq[TILE_N][8] holding the unpacked quarter). It is the obvious win
            // on paper -- unpack is ~3 ops against the 1 FMA that consumes it --
            // and it did help the isolated benchmark slightly (3.84 -> 3.79 ms on
            // a 311 MB lm_head at M=4). In the full model it lost, on every shape:
            // 37.1 -> 41.1 ms for the 36 gate/up projections, 13.2 -> 15.4 for
            // q/o, 92 -> 100 ms on the whole verify call. The extra live state
            // costs more in latency hiding on cold weights than it saves in ALU,
            // and in-model these weights are always cold. Left out deliberately.
            //
            // Accumulation order changes (four chained 8-FMA runs per group rather
            // than one 32-FMA run), which moves the last bits; measured worst-case
            // relative error stays ~2e-4 against a 2e-2 tolerance.
#pragma unroll
            for (int tm = 0; tm < TILE_M; tm++) {
                const int tm_r = (tm < rows) ? tm : 0;

                float acc[TILE_N];
#pragma unroll
                for (int tn = 0; tn < TILE_N; tn++) acc[tn] = 0.0f;
                float a_sum = 0.0f;

#pragma unroll
                for (int q = 0; q < 4; q++) {
                    float a8[8];
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        a8[i] = read_a(tm_r, k32, q * 8 + i);
                        a_sum += a8[i];
                    }
#pragma unroll
                    for (int tn = 0; tn < TILE_N; tn++) {
                        const uint32_t w = (q == 0)   ? b_pk[tn].x
                                           : (q == 1) ? b_pk[tn].y
                                           : (q == 2) ? b_pk[tn].z
                                                      : b_pk[tn].w;
#pragma unroll
                        for (int i = 0; i < 8; i++)
                            acc[tn] = __fmaf_rn(
                                a8[i],
                                static_cast<float>((w >> (i * 4)) & 0xF),
                                acc[tn]);
                    }
                }

#pragma unroll
                for (int tn = 0; tn < TILE_N; tn++) {
                    const float zv = has_zp ? zv_h[tn] : 8.0f;
                    partial[tm][tn] += (acc[tn] - a_sum * zv) * sv[tn];
                }
            }
        }
    }

    // ---- Phase 1b: 16-nibble (64-bit) remainder (K%32 ≥ 16) ----
    {
        const int k16_base = num_u128 * 32;
        const int num_u64 = (static_cast<int>(K) - k16_base) / 16;
        for (int idx = tid; idx < num_u64; idx += BLOCK_SIZE) {
            const int k16 = k16_base + idx * 16;
            const int grp = k16 >> bs_shift;

            uint2   b_pk[TILE_N];
            float   sv[TILE_N];
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++) {
                b_pk[tn] = *reinterpret_cast<const uint2*>(
                                &b_ptr(tn)[(k16_base / 2) + idx * 8]);
                sv[tn]   = static_cast<float>(s_ptr(tn)[grp]);
            }
            float zv_h[TILE_M > 1 ? TILE_N : 1];
            if (TILE_M > 1 && has_zp) {
#pragma unroll
                for (int tn = 0; tn < TILE_N; tn++)
                    zv_h[tn] = read_zp(zp_row(tn), grp);
            }

            if constexpr (TILE_M == 1) {
                float a_vals[16];
                float a_sum = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; i++) {
                    a_vals[i] = read_a(0, k16, i);
                    a_sum += a_vals[i];
                }
                const float a_sum_x_default_zp = a_sum * 8.0f;

#pragma unroll
                for (int tn = 0; tn < TILE_N; tn++) {
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        dot = __fmaf_rn(a_vals[i],
                               static_cast<float>((b_pk[tn].x >> (i * 4)) & 0xF), dot);
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        dot = __fmaf_rn(a_vals[8 + i],
                               static_cast<float>((b_pk[tn].y >> (i * 4)) & 0xF), dot);

                    if (has_zp) {
                        partial[0][tn] += (dot - a_sum * read_zp(zp_row(tn), grp))
                                          * sv[tn];
                    } else {
                        partial[0][tn] += (dot - a_sum_x_default_zp) * sv[tn];
                    }
                }
            } else {
                // Halved for the same reason phase 1 is quartered: an unrolled
                // row loop would otherwise hold TILE_M copies of a 16-wide A
                // window. Only runs when K % 32 != 0, but it shares the
                // function's register budget, so it cannot be the peak.
#pragma unroll
                for (int tm = 0; tm < TILE_M; tm++) {
                    const int tm_r = (tm < rows) ? tm : 0;  // see phase 1

                    float acc[TILE_N];
#pragma unroll
                    for (int tn = 0; tn < TILE_N; tn++) acc[tn] = 0.0f;
                    float a_sum = 0.0f;

#pragma unroll
                    for (int q = 0; q < 2; q++) {
                        float a8[8];
#pragma unroll
                        for (int i = 0; i < 8; i++) {
                            a8[i] = read_a(tm_r, k16, q * 8 + i);
                            a_sum += a8[i];
                        }
#pragma unroll
                        for (int tn = 0; tn < TILE_N; tn++) {
                            const uint32_t w = (q == 0) ? b_pk[tn].x : b_pk[tn].y;
#pragma unroll
                            for (int i = 0; i < 8; i++)
                                acc[tn] = __fmaf_rn(
                                    a8[i],
                                    static_cast<float>((w >> (i * 4)) & 0xF),
                                    acc[tn]);
                        }
                    }

#pragma unroll
                    for (int tn = 0; tn < TILE_N; tn++) {
                        const float zv = has_zp ? zv_h[tn] : 8.0f;
                        partial[tm][tn] += (acc[tn] - a_sum * zv) * sv[tn];
                    }
                }
            }
        }
    }

    // ---- Phase 2: 8-nibble (32-bit) middle (K%8 remainder after uint4+uint2) ----
    {
        const int k8_base   = (static_cast<int>(K) / 16) * 16;
        const int num_u32_m = (static_cast<int>(K) - k8_base) / 8;
        for (int idx2 = tid; idx2 < num_u32_m; idx2 += BLOCK_SIZE) {
            const int k8  = k8_base + idx2 * 8;
            const int grp = k8 >> bs_shift;

            uint32_t b_pk[TILE_N];
            float    sv[TILE_N];
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++) {
                b_pk[tn] = *reinterpret_cast<const uint32_t*>(
                                &b_ptr(tn)[k8 / 2]);
                sv[tn]   = static_cast<float>(s_ptr(tn)[grp]);
            }
            float zv_h[TILE_M > 1 ? TILE_N : 1];
            if (TILE_M > 1 && has_zp) {
#pragma unroll
                for (int tn = 0; tn < TILE_N; tn++)
                    zv_h[tn] = read_zp(zp_row(tn), grp);
            }

#pragma unroll
            for (int tm = 0; tm < TILE_M; tm++) {
                const int tm_r = (TILE_M == 1 || tm < rows) ? tm : 0;

                float a_vals[8];
                float a_sum = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    a_vals[i] = read_a(tm_r, k8, i);
                    a_sum += a_vals[i];
                }
                const float a_sum_x_default_zp = a_sum * 8.0f;

#pragma unroll
                for (int tn = 0; tn < TILE_N; tn++) {
                    float dot = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        dot = __fmaf_rn(a_vals[i],
                               static_cast<float>((b_pk[tn] >> (i * 4)) & 0xF), dot);

                    if (has_zp) {
                        float zv = (TILE_M > 1) ? zv_h[tn] : read_zp(zp_row(tn), grp);
                        partial[tm][tn] += (dot - a_sum * zv) * sv[tn];
                    } else {
                        partial[tm][tn] += (dot - a_sum_x_default_zp) * sv[tn];
                    }
                }
            }
        }
    }

    // ---- Phase 3: scalar tail (K%8 remainder) ----
    {
        const int k_tail = (static_cast<int>(K) / 8) * 8;
        for (int k = k_tail + tid; k < static_cast<int>(K);
             k += BLOCK_SIZE) {
            const int   grp    = k >> bs_shift;
            const int   nibble = k & 1;

#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++) {
                float sv = static_cast<float>(s_ptr(tn)[grp]);
                float zv = has_zp ? read_zp(zp_row(tn), grp) : 8.0f;
                uint8_t packed = b_ptr(tn)[k / 2];
                float   qval   = (nibble == 0)
                                   ? static_cast<float>(packed & 0xF)
                                   : static_cast<float>(packed >> 4);
#pragma unroll
                for (int tm = 0; tm < TILE_M; tm++) {
                    const int tm_r = (TILE_M == 1 || tm < rows) ? tm : 0;
                    partial[tm][tn] += read_a(tm_r, k, 0) * (qval - zv) * sv;
                }
            }
        }
    }

    // --- Reduction: warp shuffle then shared memory ---
    // RDNA 3/3.5 (gfx11xx) runs wave32 by default. Compile-time constant
    // for warp_size allows the compiler to dead-strip unused branches.
    // Compile-time wavefront size (32 on RDNA, 64 on CDNA/MI350). For a block
    // smaller than a hardware wave (e.g. BLOCK_SIZE=32 on wave64) only the first
    // BLOCK_SIZE lanes are live, so the single-wave shuffle tree below must start
    // at BLOCK_SIZE/2 -- starting at WARP_SIZE/2 would fold in inactive lanes.
    constexpr int WARP_SIZE = HIPDNN_WAVE_SIZE;
    const int warp_id   = tid / WARP_SIZE;
    const int lane_id   = tid % WARP_SIZE;
    constexpr int NUM_WARPS = (BLOCK_SIZE + WARP_SIZE - 1) / WARP_SIZE;
    constexpr int RED_W = BLOCK_SIZE < WARP_SIZE ? BLOCK_SIZE : WARP_SIZE;

#pragma unroll
    for (int tm = 0; tm < TILE_M; tm++) {
#pragma unroll
        for (int tn = 0; tn < TILE_N; tn++) {
            for (int offset = RED_W >> 1; offset > 0; offset >>= 1)
                partial[tm][tn] += __shfl_down(partial[tm][tn], offset);
        }
    }

    // NOTE: nontemporal stores were tried here but regressed perf by ~3% on
    // gfx1150 LPDDR5X — the output is too small (28KB) to pollute cache, and NT
    // writes compete with read traffic on the shared memory bus.
    auto store = [&](int tm, int tn, float val)
                     __attribute__((always_inline)) -> void {
        if (TILE_M > 1 && tm >= rows) return;
        int64_t n = n_base + tn;
        if (n >= N) return;
        if (bias)
            val += static_cast<float>(bias[n]);
        if constexpr (COL_MAJOR)
            output[n * M + m0 + tm] = static_cast<__half>(val);
        else
            output[batch * M * N + (m0 + tm) * N + n] = static_cast<__half>(val);
    };

    // Single warp (BLOCK_SIZE==32 in wave32): shuffle has the final result.
    if constexpr (BLOCK_SIZE <= WARP_SIZE) {
        if (lane_id == 0) {
#pragma unroll
            for (int tm = 0; tm < TILE_M; tm++)
#pragma unroll
                for (int tn = 0; tn < TILE_N; tn++)
                    store(tm, tn, partial[tm][tn]);
        }
    } else {
        __shared__ float warp_sums[TILE_M * TILE_N * NUM_WARPS];

        if (lane_id == 0) {
#pragma unroll
            for (int tm = 0; tm < TILE_M; tm++)
#pragma unroll
                for (int tn = 0; tn < TILE_N; tn++)
                    warp_sums[(tm * TILE_N + tn) * NUM_WARPS + warp_id] =
                        partial[tm][tn];
        }
        __syncthreads();

        if (warp_id == 0) {
#pragma unroll
            for (int tm = 0; tm < TILE_M; tm++) {
#pragma unroll
                for (int tn = 0; tn < TILE_N; tn++) {
                    float val =
                        (lane_id < NUM_WARPS)
                            ? warp_sums[(tm * TILE_N + tn) * NUM_WARPS + lane_id]
                            : 0.0f;
                    for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1)
                        val += __shfl_down(val, offset);

                    if (lane_id == 0)
                        store(tm, tn, val);
                }
            }
        }
    }
}

template <int BLOCK_SIZE, int TILE_N, bool COL_MAJOR = false, int TILE_M = 1>
__global__ __launch_bounds__(BLOCK_SIZE)
__attribute__((amdgpu_waves_per_eu(GEMV4_WAVES_MIN(TILE_N, TILE_M),
                                   GEMV4_WAVES_MAX(TILE_N, TILE_M))))
void matmul_nbits_gemv_kernel(
    const __half* __restrict__ A,
    const uint8_t* __restrict__ B,
    const __half* __restrict__ scales,
    const uint8_t* __restrict__ zp,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int64_t M, int64_t N, int64_t K,
    int64_t block_size)
{
    matmul_nbits_gemv_device<BLOCK_SIZE, TILE_N, COL_MAJOR, TILE_M, false>(
        A, B, scales, zp, bias, output, M, N, K, block_size);
}

#if defined(HIP_EP_DEVICE_ONLY)
#define HIPEP_NATIVE_MATMUL_NBITS_GEMV_U4_PAIR(BS, TN)                         \
  extern "C" __global__ __launch_bounds__(BS)                                  \
      __attribute__((amdgpu_waves_per_eu(GEMV4_WAVES_MIN(TN, 1),               \
                                         GEMV4_WAVES_MAX(TN, 1)))) void        \
      hipep_native_matmul_nbits_gemv_u4_f16_bs##BS##_tn##TN(                   \
          const __half* __restrict__ A, const uint8_t* __restrict__ B,         \
          const __half* __restrict__ scales, const uint8_t* __restrict__ zp,   \
          __half* __restrict__ output, int64_t M, int64_t N, int64_t K,        \
          int64_t block_size) {                                                \
    matmul_nbits_gemv_device<BS, TN, false, 1, true>(                          \
        A, B, scales, zp, nullptr, output, M, N, K, block_size);               \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(BS)                                  \
      __attribute__((amdgpu_waves_per_eu(GEMV4_WAVES_MIN(TN, 1),               \
                                         GEMV4_WAVES_MAX(TN, 1)))) void        \
      hipep_native_matmul_nbits_gemv_u4_f16_bs##BS##_tn##TN##_bias(            \
          const __half* __restrict__ A, const uint8_t* __restrict__ B,         \
          const __half* __restrict__ scales, const uint8_t* __restrict__ zp,   \
          const __half* __restrict__ bias, __half* __restrict__ output,        \
          int64_t M, int64_t N, int64_t K, int64_t block_size) {               \
    matmul_nbits_gemv_device<BS, TN, false, 1, true>(                          \
        A, B, scales, zp, bias, output, M, N, K, block_size);                  \
  }

HIPEP_NATIVE_MATMUL_NBITS_GEMV_U4_PAIR(64, 4)
HIPEP_NATIVE_MATMUL_NBITS_GEMV_U4_PAIR(128, 4)
HIPEP_NATIVE_MATMUL_NBITS_GEMV_U4_PAIR(256, 4)
HIPEP_NATIVE_MATMUL_NBITS_GEMV_U4_PAIR(128, 8)
#undef HIPEP_NATIVE_MATMUL_NBITS_GEMV_U4_PAIR
#else // !defined(HIP_EP_DEVICE_ONLY)

/* =======================================================================
 * Section 1c: W4A8 integer-dot-product (dp4a) GEMV path  [decode + verify]
 *
 * WHY: the int4 GEMV kernel above is dequant-ALU-bound, not bandwidth-bound
 * (external RDNA3 W4A16 roofline: ~4-6 ALU instructions per weight byte --
 * shift + mask + int->float convert + fp32 FMA -- before a weight enters the
 * dot). This path replaces that chain with the gfx11 signed/unsigned integer
 * dot builtin `v_dot4_i32_iu8` (`__builtin_amdgcn_sudot4`): each instruction
 * folds 4 MACs, so 8 nibbles cost 2 sudot4 + a few mask/shift ops instead of
 * 8 float-converts + 8 fp32 FMAs.
 *
 * Precondition: the activation row is dynamically quantized to per-group int8
 * once per token by `matmul_nbits_quant_act_i8_kernel` below (amortized across
 * all N output columns), and packed nibble-DEINTERLEAVED so the weight's
 * even/odd nibble split (`x & 0x0F0F0F0F` / `(x>>4) & 0x0F0F0F0F`) pairs
 * byte-for-byte with the activation without any per-column reshuffle.
 *
 * Factored dequant (integer): with a[k] ~= a_scale[grp] * aq[k] (int8),
 *   out = sum_k a[k]*(w[k]-zp)*scale[grp]
 *       = a_scale[grp] * scale[grp] * ( dot_int(aq, w) - zp * sum(aq) )
 * where dot_int and sum(aq) are int32 (sum via sudot4 against 0x01010101),
 * and a_scale/scale/zp are per-group constants.
 *
 * Only the K%32==0 main path is implemented (all target decode shapes have
 * K a multiple of 32); the dispatcher falls back to the fp GEMV otherwise.
 *
 * TILE_M extends the same idea to the speculative verify pass. That pass runs
 * M = k+1 rows through the identical weights, and on the fp path those weights
 * are the binding cost twice over: read once per row-tile at best, and
 * dequantized once per row always, since the nibble unpack sits inside the row
 * loop. The integer-dot form removes the second cost outright -- the two mask
 * operations that split a uint32 of packed nibbles into even/odd bytes are
 * per-weight, not per-row, and every row after the first adds only two sudot4.
 * Against the fp M-blocked path's shift + mask + convert + FMA per weight per
 * row, that is ~16x less row-dependent arithmetic, which is what it takes to
 * turn a read-once kernel from ALU-bound back into traffic-bound.
 * ======================================================================= */

// Deinterleaved-int8 activation layout, per 8-element chunk c (k = 8c + p):
//   bytes[8c+0..3] = {aq[8c+0], aq[8c+2], aq[8c+4], aq[8c+6]}   (a_lo, even p)
//   bytes[8c+4..7] = {aq[8c+1], aq[8c+3], aq[8c+5], aq[8c+7]}   (a_hi, odd p)
// This matches the byte order produced by masking a packed-nibble uint32 with
// 0x0F0F0F0F (even nibbles) and (>>4)&0x0F0F0F0F (odd nibbles). One block per
// (K-group, row); group boundaries are 8-aligned (block_size is a power of two
// >= 32), so no chunk straddles a group. Rows are quantized independently --
// each gets its own per-group scale -- because they are different tokens and a
// shared scale would let one row's outliers cost every other row precision.
template <int BLOCK_SIZE>
__global__ void matmul_nbits_quant_act_i8_kernel(
    const __half* __restrict__ A_all,
    int8_t*       __restrict__ a_qb_all,
    float*        __restrict__ a_scale_all,
    int64_t K, int64_t block_size, int64_t k_blocks)
{
    const int64_t row = blockIdx.y;
    const __half* __restrict__ A     = A_all + row * K;
    int8_t*       __restrict__ a_qb  = a_qb_all + row * K;
    float*        __restrict__ a_scale = a_scale_all + row * k_blocks;

    const int64_t grp = blockIdx.x;
    const int64_t g0  = grp * block_size;
    const int64_t g1  = min(g0 + block_size, K);
    const int     tid = threadIdx.x;

    // Pass 1: per-group max|A| reduction (warp shuffle + LDS).
    float local_max = 0.0f;
    for (int64_t k = g0 + tid; k < g1; k += BLOCK_SIZE)
        local_max = fmaxf(local_max, fabsf(static_cast<float>(A[k])));

    // Wave-portable (32 on RDNA, 64 on CDNA/MI350). RED_W caps the shuffle to
    // the active lanes for a sub-wave block, and the per-wave fan-in index uses
    // tid / WARP_SIZE rather than a hard-coded /32.
    constexpr int WARP_SIZE = HIPDNN_WAVE_SIZE;
    constexpr int NUM_WARPS = (BLOCK_SIZE + WARP_SIZE - 1) / WARP_SIZE;
    constexpr int RED_W = BLOCK_SIZE < WARP_SIZE ? BLOCK_SIZE : WARP_SIZE;
    for (int off = RED_W >> 1; off > 0; off >>= 1)
        local_max = fmaxf(local_max, __shfl_down(local_max, off));

    __shared__ float smax[NUM_WARPS > 0 ? NUM_WARPS : 1];
    if ((tid & (WARP_SIZE - 1)) == 0)
        smax[tid / WARP_SIZE] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < NUM_WARPS; i++)
            m = fmaxf(m, smax[i]);
        smax[0] = m;
    }
    __syncthreads();

    const float gmax      = smax[0];
    const float scale     = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 1.0f;
    const float inv_scale = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    if (tid == 0)
        a_scale[grp] = scale;

    // Pass 2: quantize + deinterleaved-pack write (byte writes, no conflict).
    for (int64_t k = g0 + tid; k < g1; k += BLOCK_SIZE) {
        int q = __float2int_rn(static_cast<float>(A[k]) * inv_scale);
        q = max(-127, min(127, q));
        const int64_t c = k >> 3;
        const int     p = static_cast<int>(k & 7);
        const int64_t byte_off =
            (p & 1) ? (c * 8 + 4 + (p >> 1)) : (c * 8 + (p >> 1));
        a_qb[byte_off] = static_cast<int8_t>(q);
    }
}

// dp4a GEMV: mirrors matmul_nbits_gemv_kernel's main uint4 phase, but the
// per-element dequant/FMA chain is replaced by two sudot4 per 8 nibbles.
// Row-major only; requires K % 32 == 0. Reads the per-group int8 activation
// (a_qb) + scales (a_scale) prepared ONCE per call by
// matmul_nbits_quant_act_i8_kernel above -- the quant is amortized across all
// N/TILE_N column blocks (fusing it into the GEMV instead re-quantizes A in
// every block, which is a net loss: measured ~1.3-2x slower on decode shapes
// because the redundant fp16 read + convert per block dwarfs the one launch it
// would save).
//
// TILE_M rows share one pass over B. Unlike the fp kernel this does not need
// the A window quartered to stay off scratch: a row's contribution to a 32-wide
// K step is 8 ints of deinterleaved int8 (a_lo/a_hi), not 32 floats, so at
// TILE_M=4 the whole activation tile is 32 registers rather than 128.
//
// The occupancy request differs from the fp kernel's and must: this kernel had
// no waves_per_eu attribute at all before TILE_M existed, and giving the
// single-row instantiation the fp path's (9, 9) cost 2.2x on a 311 MB lm_head
// at M=1 (2.24 -> 5.02 ms) -- a 170-register budget the integer path does not
// fit. (1, 16) is the wave32 architectural range, i.e. no constraint, which
// restores the codegen the decode path was tuned with. TILE_M > 1 still needs
// the cap for the same reason the fp kernel does: the accumulator tile has to
// stay in registers.
#define DP4A_WAVES_MIN(TM) 1
#define DP4A_WAVES_MAX(TM) ((TM) > 1 ? 4 : 16)

template <int BLOCK_SIZE, int TILE_N, int TILE_M = 1, typename ZpT = uint8_t>
__global__
__attribute__((amdgpu_waves_per_eu(DP4A_WAVES_MIN(TILE_M),
                                   DP4A_WAVES_MAX(TILE_M))))
void matmul_nbits_gemv_dp4a_kernel(
    const int8_t*  __restrict__ a_qb,
    const float*   __restrict__ a_scale,
    const uint8_t* __restrict__ B,
    const __half*  __restrict__ scales,
    const ZpT*     __restrict__ zp,
    const __half*  __restrict__ bias,
    __half*        __restrict__ output,
    int64_t M, int64_t N, int64_t K, int64_t block_size)
{
    const int64_t n_base = static_cast<int64_t>(blockIdx.x) * TILE_N;
    const int64_t m0     = static_cast<int64_t>(blockIdx.y) * TILE_M;
    const int     tid    = threadIdx.x;
    const int64_t k_blocks = (K + block_size - 1) / block_size;
    const int     bs_shift =
        __builtin_ctzll(static_cast<unsigned long long>(block_size));
    const bool has_zp = (zp != nullptr);

    if (m0 >= M) return;
    const int rows = (TILE_M == 1)
                       ? 1
                       : static_cast<int>((M - m0) < TILE_M ? (M - m0) : TILE_M);

    // Held in registers at TILE_M == 1, recomputed at TILE_M > 1 -- the same
    // trade the fp M-blocked kernel makes, for the same reason.
    constexpr int NADDR = (TILE_M == 1) ? TILE_N : 1;
    [[maybe_unused]] const uint8_t* b_base_arr[NADDR];
    [[maybe_unused]] const __half*  s_rows[NADDR];
    [[maybe_unused]] int64_t        n_idx[NADDR];
    if constexpr (TILE_M == 1) {
#pragma unroll
        for (int tn = 0; tn < NADDR; tn++) {
            int64_t n  = n_base + tn;
            int64_t sn = (n < N) ? n : 0;
            n_idx[tn]  = sn;
            b_base_arr[tn] = B + sn * (K / 2);
            s_rows[tn] = scales + sn * k_blocks;
        }
    }
    auto col_idx = [&](int tn) __attribute__((always_inline)) -> int64_t {
        if constexpr (TILE_M == 1) return n_idx[tn];
        else return n_base + ((n_base + tn < N) ? tn : 0);
    };
    auto b_ptr = [&](int tn) __attribute__((always_inline)) -> const uint8_t* {
        if constexpr (TILE_M == 1) return b_base_arr[tn];
        else return B + col_idx(tn) * (K / 2);
    };
    auto s_ptr = [&](int tn) __attribute__((always_inline)) -> const __half* {
        if constexpr (TILE_M == 1) return s_rows[tn];
        else return scales + col_idx(tn) * k_blocks;
    };

    float partial[TILE_M][TILE_N];
#pragma unroll
    for (int tm = 0; tm < TILE_M; tm++)
#pragma unroll
        for (int tn = 0; tn < TILE_N; tn++)
            partial[tm][tn] = 0.0f;

    const int num_u128 = static_cast<int>(K / 32);
    for (int idx = tid; idx < num_u128; idx += BLOCK_SIZE) {
        const int k32 = idx * 32;
        const int grp = k32 >> bs_shift;

        // 4 deinterleaved chunks (a_lo/a_hi) covering the 32 activations, for
        // each row this block owns. Out-of-range rows alias the block's first
        // row and are dropped at the store: the row loop has to stay a
        // compile-time unroll or partial[][] gets a runtime index and spills
        // to scratch.
        int   a_lo[TILE_M][4], a_hi[TILE_M][4];
        int   a_sum_q[TILE_M];
        float a_sc[TILE_M];
#pragma unroll
        for (int tm = 0; tm < TILE_M; tm++) {
            const int64_t m = m0 + ((TILE_M == 1 || tm < rows) ? tm : 0);
            const int8_t* aq = a_qb + m * K + static_cast<int64_t>(idx) * 32;
            a_sc[tm] = a_scale[m * k_blocks + grp];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                a_lo[tm][j] = *reinterpret_cast<const int*>(aq + j * 8);
                a_hi[tm][j] = *reinterpret_cast<const int*>(aq + j * 8 + 4);
            }
            // sum(aq) over the 32 elements: signed-int8 dot against all-ones.
            int s = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                s = hipdnn_sudot4(a_lo[tm][j], 0x01010101, s);
                s = hipdnn_sudot4(a_hi[tm][j], 0x01010101, s);
            }
            a_sum_q[tm] = s;
        }

#pragma unroll
        for (int tn = 0; tn < TILE_N; tn++) {
            uint4 b = *reinterpret_cast<const uint4*>(&b_ptr(tn)[idx * 16]);
            const unsigned comp[4] = {b.x, b.y, b.z, b.w};
            int dot[TILE_M];
#pragma unroll
            for (int tm = 0; tm < TILE_M; tm++) dot[tm] = 0;
            // The two masks below are what TILE_M amortises: they split the
            // packed nibbles once per weight, and every extra row costs only
            // the two sudot4 that consume the result.
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int lo_w = static_cast<int>(comp[j] & 0x0F0F0F0Fu);
                const int hi_w = static_cast<int>((comp[j] >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                for (int tm = 0; tm < TILE_M; tm++) {
                    dot[tm] = hipdnn_sudot4(a_lo[tm][j], lo_w, dot[tm]);
                    dot[tm] = hipdnn_sudot4(a_hi[tm][j], hi_w, dot[tm]);
                }
            }
            const float sv = static_cast<float>(s_ptr(tn)[grp]);
            if constexpr (sizeof(ZpT) == 2) {
                const float zv = has_zp
                                     ? static_cast<float>(zp[col_idx(tn) * k_blocks + grp])
                                     : 8.0f;
#pragma unroll
                for (int tm = 0; tm < TILE_M; tm++)
                    partial[tm][tn] += a_sc[tm] * sv *
                                       (static_cast<float>(dot[tm]) -
                                        static_cast<float>(a_sum_q[tm]) * zv);
            } else {
                const int zv = has_zp
                                   ? static_cast<int>(zp[col_idx(tn) * k_blocks + grp])
                                   : 8;
#pragma unroll
                for (int tm = 0; tm < TILE_M; tm++)
                    partial[tm][tn] += a_sc[tm] * sv *
                                       static_cast<float>(dot[tm] - a_sum_q[tm] * zv);
            }
        }
    }

    // --- Reduction: warp shuffle then shared memory (mirrors int4 path) ---
    // Compile-time wavefront size (32 on RDNA, 64 on CDNA/MI350). For a block
    // smaller than a hardware wave (e.g. BLOCK_SIZE=32 on wave64) only the first
    // BLOCK_SIZE lanes are live, so the single-wave shuffle tree below must start
    // at BLOCK_SIZE/2 -- starting at WARP_SIZE/2 would fold in inactive lanes.
    constexpr int WARP_SIZE = HIPDNN_WAVE_SIZE;
    const int warp_id   = tid / WARP_SIZE;
    const int lane_id   = tid % WARP_SIZE;
    constexpr int NUM_WARPS = (BLOCK_SIZE + WARP_SIZE - 1) / WARP_SIZE;
    constexpr int RED_W = BLOCK_SIZE < WARP_SIZE ? BLOCK_SIZE : WARP_SIZE;

#pragma unroll
    for (int tm = 0; tm < TILE_M; tm++) {
#pragma unroll
        for (int tn = 0; tn < TILE_N; tn++) {
            for (int offset = RED_W >> 1; offset > 0; offset >>= 1)
                partial[tm][tn] += __shfl_down(partial[tm][tn], offset);
        }
    }

    auto store = [&](int tm, int tn, float val)
                     __attribute__((always_inline)) -> void {
        if (TILE_M > 1 && tm >= rows) return;
        int64_t n = n_base + tn;
        if (n >= N) return;
        if (bias)
            val += static_cast<float>(bias[n]);
        output[(m0 + tm) * N + n] = static_cast<__half>(val);
    };

    if constexpr (BLOCK_SIZE <= WARP_SIZE) {
        if (lane_id == 0) {
#pragma unroll
            for (int tm = 0; tm < TILE_M; tm++)
#pragma unroll
                for (int tn = 0; tn < TILE_N; tn++)
                    store(tm, tn, partial[tm][tn]);
        }
    } else {
        __shared__ float warp_sums[TILE_M * TILE_N * NUM_WARPS];
        if (lane_id == 0) {
#pragma unroll
            for (int tm = 0; tm < TILE_M; tm++)
#pragma unroll
                for (int tn = 0; tn < TILE_N; tn++)
                    warp_sums[(tm * TILE_N + tn) * NUM_WARPS + warp_id] =
                        partial[tm][tn];
        }
        __syncthreads();
        if (warp_id == 0) {
#pragma unroll
            for (int tm = 0; tm < TILE_M; tm++) {
#pragma unroll
                for (int tn = 0; tn < TILE_N; tn++) {
                    float val =
                        (lane_id < NUM_WARPS)
                            ? warp_sums[(tm * TILE_N + tn) * NUM_WARPS + lane_id]
                            : 0.0f;
                    for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1)
                        val += __shfl_down(val, offset);
                    if (lane_id == 0)
                        store(tm, tn, val);
                }
            }
        }
    }
}

/* -----------------------------------------------------------------------
 * GEMV Autotune: config table, dispatch, benchmark, cache
 * ----------------------------------------------------------------------- */

struct GemvConfig {
    int threads;
    int tile_n;
};

static constexpr GemvConfig kGemvConfigs[] = {
    // BLOCK_SIZE=32: single warp (wave32) — shuffle-only reduction, no LDS
    { 32, 1}, { 32, 2}, { 32, 4}, { 32, 8},
    { 64, 1}, { 64, 2}, { 64, 4}, { 64, 8}, { 64, 16},
    {128, 1}, {128, 2}, {128, 4}, {128, 8}, {128, 16},
    {256, 1}, {256, 2}, {256, 4}, {256, 8}, {256, 16},
    {512, 1}, {512, 2}, {512, 4}, {512, 8}, {512, 16},
    {1024, 1}, {1024, 2}, {1024, 4}, {1024, 8}, {1024, 16},
    /* TILE_N stops at 16 on purpose.
     *
     * Every kernel that reads this table stages TILE_N B-vectors into registers
     * before consuming any of them, so the hot loop holds a uint4 (or uint2/
     * uint3) per column plus a scale and a running sum per column. At TILE_N=64
     * the B array alone is 256 VGPRs -- the entire per-thread budget on gfx1151
     * -- and the tail spills: 732-1436 B of scratch depending on bit width, and
     * 68-364 B still at TILE_N=32. Those were the only kernels in this file
     * with any scratch at all.
     *
     * They also never won. Across 50 autotune runs (u4 / i8 / u3 / u2 / dp4a,
     * five shapes each, with and without zero points) the winner was always
     * TILE_N <= 8; the best TILE_N>=32 candidate was 1.13x-3.1x slower and the
     * best TILE_N=64 candidate 2.45x-9.3x slower, never once inside the noise.
     * They cost 31% of the sweep time to measure and discard, because being the
     * slowest candidates they dominate it. */
};
static constexpr int kNumGemvConfigs =
    static_cast<int>(sizeof(kGemvConfigs) / sizeof(kGemvConfigs[0]));

// VGPRs per SIMD of the code object this process runs, which is not always the
// device's: a gfx1151 runs the gfx11-generic code object (1024) unless the
// build has a gfx1151 one (1536). Read once from the device.
__device__ int g_gemv_vgprs_per_simd = HIPDNN_VGPRS_PER_SIMD;

static int gemvCodeObjectVgprsPerSimd()
{
    static const int v = [] {
        int x = 1024;
        if (hipMemcpyFromSymbol(&x, HIP_SYMBOL(g_gemv_vgprs_per_simd), sizeof(x)) != hipSuccess) {
            (void)hipGetLastError();
            x = 1024;
        }
        return x;
    }();
    return v;
}

static void launchGemvConfig(
    int config_id, hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const uint8_t* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs,
    bool col_major = false)
{
    auto& c = kGemvConfigs[config_id];
    // M == 1 without zero points: col-major and row-major A are the same single
    // row, and the row-major instantiation computes the identical result with a
    // compile-time A stride. The col-major one indexes A with the runtime stride
    // M (see read_a), which ROCm 7.16 compiles to a 64-bit multiply per element:
    // +30% instructions in the decode loop, 1.2x slower on average, up to 1.9x.
    // A gfx1151 build keeps the col-major kernel at TILE_N = 16 (see
    // GEMV4_KEEP_COL_TN16).
    if (col_major && M == 1 && zp == nullptr && batch == 1 &&
        !(c.tile_n > 8 && gemvCodeObjectVgprsPerSimd() >= 1536))
        col_major = false;
    dim3 grid(static_cast<unsigned>((N + c.tile_n - 1) / c.tile_n),
              static_cast<unsigned>(M),
              static_cast<unsigned>(col_major ? 1 : batch));
    dim3 block(c.threads);

#define GEMV_CASE(ID, BS, TN) \
    case ID: \
        if (col_major) \
            hipLaunchKernelGGL( \
                HIP_KERNEL_NAME(matmul_nbits_gemv_kernel<BS, TN, true>), \
                grid, block, 0, stream, A, B, sc, zp, bi, out, M, N, K, bs); \
        else \
            hipLaunchKernelGGL( \
                HIP_KERNEL_NAME(matmul_nbits_gemv_kernel<BS, TN, false>), \
                grid, block, 0, stream, A, B, sc, zp, bi, out, M, N, K, bs); \
        break

    switch (config_id) {
        GEMV_CASE( 0,  32,  1);  GEMV_CASE( 1,  32,  2);
        GEMV_CASE( 2,  32,  4);  GEMV_CASE( 3,  32,  8);
        GEMV_CASE( 4,  64,  1);  GEMV_CASE( 5,  64,  2);
        GEMV_CASE( 6,  64,  4);  GEMV_CASE( 7,  64,  8);
        GEMV_CASE( 8,  64, 16);
        GEMV_CASE( 9, 128,  1);  GEMV_CASE(10, 128,  2);
        GEMV_CASE(11, 128,  4);  GEMV_CASE(12, 128,  8);
        GEMV_CASE(13, 128, 16);
        GEMV_CASE(14, 256,  1);  GEMV_CASE(15, 256,  2);
        GEMV_CASE(16, 256,  4);  GEMV_CASE(17, 256,  8);
        GEMV_CASE(18, 256, 16);
        GEMV_CASE(19, 512,  1);  GEMV_CASE(20, 512,  2);
        GEMV_CASE(21, 512,  4);  GEMV_CASE(22, 512,  8);
        GEMV_CASE(23, 512, 16);
        GEMV_CASE(24, 1024,  1); GEMV_CASE(25, 1024,  2);
        GEMV_CASE(26, 1024,  4); GEMV_CASE(27, 1024,  8);
        GEMV_CASE(28, 1024, 16);
        default: break;
    }
#undef GEMV_CASE
}

// ---------------------------------------------------------------------------
// Cold probing for the M=1 GEMV autotune.
//
// Timing launches back to back on the real weight leaves that weight in the
// 32 MB Infinity Cache after the first one, so the tuner ranks configs on cache
// behaviour. A decode step never sees it that way: 5.7 GB of weights stream past
// between one use of a tensor and the next, so every read is a DRAM read. The
// bias is systematic rather than random -- with no memory latency to hide, the
// extra waves of a wide config have nothing to do, so warm probing prefers
// narrow ones. On Qwen3-8B it picked 32- and 128-thread configs where 256
// threads is 6.8% faster over the whole decode step (36.4 -> 34.1 ms).
//
// Streaming a buffer larger than the cache before each timed launch restores the
// conditions the kernel actually runs in. HIPDNN_EP_MATMUL_TUNE_COLD=0 restores
// warm probing, which is the A/B control for the numbers above.
// ---------------------------------------------------------------------------

// Overshoots gfx1151's 32 MB Infinity Cache so no part of B survives a pass.
static constexpr size_t kGemvEvictBytes = 64u << 20;

static bool gemvTuneColdEnabled() {
    static const bool on = [] {
#ifdef _WIN32
        char buf[8];
        unsigned long n = GetEnvironmentVariableA(
            "HIPDNN_EP_MATMUL_TUNE_COLD", buf, sizeof(buf));
        return !(n > 0 && buf[0] == '0');
#else
        const char* v = getenv("HIPDNN_EP_MATMUL_TUNE_COLD");
        return !(v && v[0] == '0');
#endif
    }();
    return on;
}

// Scratch for the eviction stream. Null means probe warm -- a tuning pass that
// cannot get 64 MB should still produce a config rather than fail. The failed
// allocation's error is cleared: the tuners read hipGetLastError() to reject
// failed launches.
static void* gemvEvictAlloc() {
    if (!gemvTuneColdEnabled()) return nullptr;
    void* p = nullptr;
    if (hipMalloc(&p, kGemvEvictBytes) != hipSuccess) {
        (void)hipGetLastError();
        return nullptr;
    }
    return p;
}

static void gemvEvict(void* scratch, hipStream_t stream) {
    if (scratch) (void)hipMemsetAsync(scratch, 0, kGemvEvictBytes, stream);
}

__global__ void gemv_evict_read_kernel(const uint4* __restrict__ buf, size_t n,
                                       unsigned* sink)
{
    unsigned acc = 0;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
         i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9e3779b9u)
        *sink = acc;
}

// Eviction by reading: the cache is left holding clean lines, so the timed
// launch's misses do not first write back the dirty lines a memset leaves.
// With memset eviction a grouped config could time faster than its seed and
// then run slower inside the model.
static void* gemvEvictReadAlloc(hipStream_t stream) {
    void* p = gemvEvictAlloc();
    if (p) (void)hipMemsetAsync(p, 0, kGemvEvictBytes, stream);
    return p;
}

static void gemvEvictRead(void* scratch, hipStream_t stream) {
    if (!scratch) return;
    hipLaunchKernelGGL(gemv_evict_read_kernel, dim3(1024), dim3(256), 0, stream,
                       static_cast<const uint4*>(scratch),
                       kGemvEvictBytes / sizeof(uint4),
                       static_cast<unsigned*>(scratch));
}

// Drive `launch()` until per-iter latency plateaus at the sustained clock
// (>=60 ms total so the still-boosted first samples are not accepted, then 3
// consecutive iters within 2% of each other). Shared by all GEMV/decode
// tuners below: this APU boosts cold and throttles under sustained load, so
// every candidate must be measured at the same steady-state clock or the
// ranking is biased by table position instead of true speed.
template <typename LaunchFn>
static void settleClock(hipEvent_t ev0, hipEvent_t ev1, hipStream_t stream,
                        LaunchFn&& launch) {
    float prev = 1e30f, cur = 0.0f, total = 0.0f;
    int stable = 0;
    for (int i = 0; i < 200 && stable < 3 && total < 200.0f; i++) {
        hipEventRecord(ev0, stream);
        launch();
        hipEventRecord(ev1, stream);
        hipEventSynchronize(ev1);
        hipEventElapsedTime(&cur, ev0, ev1);
        if (total >= 60.0f && cur <= prev * 1.02f) stable++;
        else                                       stable = 0;
        prev = cur;
        total += cur;
    }
}

// Time one config: `warmup` untimed launches, then the min (peak) of `iters`
// timed launches -- a config is judged by its least-throttled sample, not an
// average that folds in throttled ones. Sub-`floor_ms` configs get extra
// iterations up to `floor_iters`: hipEventElapsedTime's own timer noise is
// comparable to the signal at that scale, so a small-iters min alone is not
// trustworthy there. A reading <= 0 is not a real duration (Windows HIP event
// timer noise at sub-0.1ms scale can yield this); it must never win the min.
// Nor can a positive reading far below the config's own median: the same timer
// now and then reports an 80 us GEMM as 10 us (beyond any chip's peak), and the
// min would give that config the point every time. A sample under half the
// median of the config's samples is such a glitch and is left out; a real peak
// (boost clock, warm cache) stays within 2x of the median.
// `evict`, when not null, streams the eviction buffer before each timed
// launch; that is recorded ahead of ev0, so it stays out of the reading.
template <typename LaunchFn>
static float timeConfigPeak(hipEvent_t ev0, hipEvent_t ev1, hipStream_t stream,
                            int warmup, int iters, int floor_iters, float floor_ms,
                            void* evict, LaunchFn&& launch) {
    for (int w = 0; w < warmup; w++) launch();

    constexpr int kMaxSamples = 32;
    float samples[kMaxSamples];
    int kept = 0;
    const int cap = floor_iters < kMaxSamples ? floor_iters : kMaxSamples;

    // Smallest sample that is not implausibly far below the median of the
    // samples taken so far (1e30 while there is none).
    auto robustPeak = [&]() {
        if (kept == 0) return 1e30f;
        float lo = 1e30f;
        for (int i = 0; i < kept; i++) lo = samples[i] < lo ? samples[i] : lo;
        if (kept < 3) return lo;
        float sorted[kMaxSamples];
        for (int i = 0; i < kept; i++) sorted[i] = samples[i];
        std::sort(sorted, sorted + kept);
        const float median = sorted[kept / 2];
        float best = 1e30f;
        for (int i = 0; i < kept; i++)
            if (samples[i] >= 0.5f * median && samples[i] < best) best = samples[i];
        return best;
    };

    float best = 1e30f;
    int iter_count = 0;
    while (iter_count < iters ||
           (best < floor_ms && iter_count < cap)) {
        gemvEvict(evict, stream);
        hipEventRecord(ev0, stream);
        launch();
        hipEventRecord(ev1, stream);
        hipEventSynchronize(ev1);
        float ms = 0.0f;
        hipEventElapsedTime(&ms, ev0, ev1);
        if (ms > 0.0f && kept < kMaxSamples) {
            samples[kept++] = ms;
            best = robustPeak();
        }
        iter_count++;
    }
    return best;
}

static int tuneGemvConfig(
    hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const uint8_t* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs,
    bool col_major = false)
{
    float best_ms = 1e30f;
    int   best_id = 8;
    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0);
    hipEventCreate(&ev1);

    constexpr int WARMUP = 3;
    constexpr int ITERS  = 5;
    constexpr int kFloorIters = 15;  // extra iters for sub-0.1ms configs

    void* evict = gemvEvictAlloc();

    settleClock(ev0, ev1, stream, [&]{
        launchGemvConfig(best_id, stream, A, B, sc, zp, bi, out,
                         M, N, K, batch, bs, col_major);
    });

    for (int cid = 0; cid < kNumGemvConfigs; cid++) {
        float cfg_best_ms = timeConfigPeak(ev0, ev1, stream, WARMUP, ITERS,
                                            kFloorIters, 0.1f, evict, [&]{
            launchGemvConfig(cid, stream, A, B, sc, zp, bi, out,
                             M, N, K, batch, bs, col_major);
        });

        MATMUL_NBITS_AUTOTUNE_LOG(
            "[custom_kernels]   config[%2d] threads=%3d tile_n=%d : %.4f ms\n",
            cid, kGemvConfigs[cid].threads, kGemvConfigs[cid].tile_n,
            cfg_best_ms);

        if (cfg_best_ms < best_ms) {
            best_ms = cfg_best_ms;
            best_id = cid;
        }
    }

    if (evict) (void)hipFree(evict);
    hipEventDestroy(ev0);
    hipEventDestroy(ev1);

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] GEMV autotune: M=%lld N=%lld K=%lld bs=%lld col_major=%d -> "
        "best config[%d] threads=%d tile_n=%d (%.4f ms/iter)\n",
        (long long)M, (long long)N, (long long)K, (long long)bs, col_major,
        best_id, kGemvConfigs[best_id].threads,
        kGemvConfigs[best_id].tile_n, best_ms);

    return best_id;
}

/* -----------------------------------------------------------------------
 * Offline LUT bridge
 *
 * Order of consultation, for every tuner below:
 *
 *   1. process map cache (in-process only, per run)     -> use it
 *   2. offline LUT                                     -> use it, and store it
 *                                                         into the map cache so
 *                                                         step 1 answers next
 *                                                         time
 *   3. runtime sweep                                   -> as before
 *
 * The map stays in front because it holds measurements from this exact machine
 * and build; the LUT's job is to make the *first* encounter with a shape free,
 * not to override something already measured locally. Writing LUT hits into the
 * map means the lookup happens once per shape per process, not per call. The
 * map lives only for the process lifetime -- the tuners no longer persist
 * winners to a %TEMP% cache file; the offline LUT is the durable source now.
 *
 * The LUT stores tile geometry rather than a config index. These helpers turn a
 * geometry back into an index against the live tables, and double as the
 * validators the lookup calls while searching: a geometry the table no longer
 * contains (or that is illegal for this shape) makes the search move on to the
 * next-nearest point instead of returning something unlaunchable.
 * ----------------------------------------------------------------------- */

namespace matmul_lut = hipdnn_ep::matmul_nbits_autotune;

/* Config source, mirroring GQA's HIPDNN_GQA_AUTOTUNE_MODE:
 *   lookup (default) - resolve from the offline LUT, falling to the in-kernel
 *                      autotune sweep only on a miss.
 *   online           - bypass the LUT and always run the in-kernel sweep (the
 *                      behaviour that predates the table), for A/B comparison.
 * Both paths are compiled in; this only picks which one a process takes.
 *
 * Precedence, as in gqa_autotune.cpp's chooseMode():
 *   HIPDNN_MATMUL_AUTOTUNE_MODE > matmul_autotune_mode provider option > lookup
 * A lever naming neither mode is dropped, so a typo in the environment variable
 * does not hide the provider option.
 *
 * Process-wide and latched on the first read, where GQA keeps a per-session
 * policy: the caches this gates (gemv_cache, dp4a_cache, wmma_cache) are
 * process-wide, so a second session choosing the other mode would read the
 * winners the first one measured anyway. Latching also keeps the environment
 * read off the dispatch path, where it would serialize decode through the CRT
 * environment lock. */

// Honours one lever, reporting a value that names neither mode.
static bool matmulNbitsModeLever(const char* value, const char* origin,
                                 bool& lookup) {
    std::string mode;
    for (const char* p = value ? value : ""; *p; p++)
        if (*p > ' ')
            mode.push_back(*p >= 'A' && *p <= 'Z' ? char(*p - 'A' + 'a') : *p);
    if (mode == "online") { lookup = false; return true; }
    if (mode == "lookup") { lookup = true;  return true; }
    if (!mode.empty())
        fprintf(stderr,
                "[custom_kernels] unrecognised %s=\"%s\" (expected \"lookup\" "
                "or \"online\"); ignored\n",
                origin, value);
    return false;
}

static bool matmulNbitsChooseMode(const char* provider_mode) {
#ifdef _WIN32
    // Win32 rather than the CRT: a static-CRT (/MT) build of this library has
    // its own environment copy, blind to what the host process set.
    char buf[32];
    const unsigned long n = GetEnvironmentVariableA(
        "HIPDNN_MATMUL_AUTOTUNE_MODE", buf, sizeof(buf));
    const char* env = (n > 0 && n < sizeof(buf)) ? buf : nullptr;
#else
    const char* env = getenv("HIPDNN_MATMUL_AUTOTUNE_MODE");
#endif
    bool lookup = true;   // build default
    if (!matmulNbitsModeLever(env, "HIPDNN_MATMUL_AUTOTUNE_MODE", lookup))
        matmulNbitsModeLever(provider_mode, "matmul_autotune_mode", lookup);
    return lookup;
}

static int g_matmul_autotune_lookup = -1;   // -1 until the first read latches it
static std::mutex g_matmul_autotune_mutex;

// `provider_mode` is consulted only by the call that latches; null means there
// is no session behind it (hip-test, the sweep driver, a direct library user).
static bool matmulNbitsMode(const char* provider_mode) {
    std::lock_guard<std::mutex> lock(g_matmul_autotune_mutex);
    if (g_matmul_autotune_lookup < 0)
        g_matmul_autotune_lookup = matmulNbitsChooseMode(provider_mode) ? 1 : 0;
    return g_matmul_autotune_lookup == 1;
}

// Session-init hook; see hip_custom_kernels.h.
extern "C" void hip_matmul_nbits_autotune_set_mode(const char* provider_mode) {
    (void)matmulNbitsMode(provider_mode);
}

static bool matmulNbitsLutLookupEnabled() { return matmulNbitsMode(nullptr); }

static int gemvConfigFromGeometry(const matmul_lut::GemvAnswer& g) {
    for (int cid = 0; cid < kNumGemvConfigs; cid++)
        if (kGemvConfigs[cid].threads == g.threads &&
            kGemvConfigs[cid].tile_n == g.tile_n)
            return cid;
    return -1;
}

static bool matmulNbitsGemvValidator(void*, const matmul_lut::GemvAnswer& g) {
    return gemvConfigFromGeometry(g) >= 0;
}

/* Returns a kGemvConfigs index from the LUT, or -1 on a miss.
 *
 * The WMMA validator is null here: a Decode/DecodeDp4a lookup can only reach a
 * point whose payload is Gemv (pointConsistent enforces that at load), so a
 * Wmma answer on this path would be a malformed table and is rejected. */
static int matmulNbitsLutGemvConfig(matmul_lut::Phase phase, int M, int N, int K, int gs,
                           bool has_zp, int bits = 4) {
    if (!matmulNbitsLutLookupEnabled()) return -1;   // online mode: sweep, skip the LUT
    matmul_lut::Request req;
    req.phase = phase;
    req.bits = bits;
    req.m = M;
    req.n = N;
    req.k = K;
    req.group_size = gs;
    req.has_zp = has_zp;
    const matmul_lut::Result r =
        matmul_lut::resolve(req, nullptr, matmulNbitsGemvValidator, nullptr);
    if (r.source == matmul_lut::Source::None) return -1;
    const int cid = gemvConfigFromGeometry(r.gemv);
    if (cid >= 0)
        MATMUL_NBITS_AUTOTUNE_LOG(
            "[custom_kernels] LUT hit (src=%d d=%.3f) M=%d N=%d K=%d gs=%d -> "
            "config[%d]\n",
            static_cast<int>(r.source), r.distance, M, N, K, gs, cid);
    return cid;
}

static std::unordered_map<std::string, int> gemv_cache;
static std::mutex gemv_tune_mutex;

static std::string gemvCacheKey(int64_t M, int64_t N, int64_t K, int64_t bs,
                                bool col_major, bool has_zp) {
    // has_zp must be in the key: the asym path executes one extra read_zp +
    // fp32 mul per K-tile per N-tile, so its optimal (threads, tile_n) can
    // differ from the sym tune. Without it, a process that loads both sym and
    // asym variants would silently reuse the wrong autotune result for one of
    // them. (WMMA path's autotune key already includes has_zp — keep parity.)
    return std::to_string(M) + "_" + std::to_string(N) + "_" +
           std::to_string(K) + "_" + std::to_string(bs) + "_" +
           (col_major ? "1" : "0") + "_" + (has_zp ? "1" : "0");
}

static int getOrTuneGemvConfig(
    hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const uint8_t* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs,
    bool col_major = false)
{
    // M=1: col_major and row_major layouts are identical (single row) —
    // reuse the row_major autotune result to avoid a redundant tuning pass.
    bool effective_col_major = (M == 1) ? false : col_major;
    std::string key = gemvCacheKey(M, N, K, bs, effective_col_major,
                                   /*has_zp=*/zp != nullptr);

    std::lock_guard<std::mutex> lock(gemv_tune_mutex);

    auto it = gemv_cache.find(key);
    if (it != gemv_cache.end())
        return it->second;

    // Map miss: try the offline table before paying for a sweep. A hit is
    // memoized in the in-process map so this shape never consults the LUT again.
    const int lut = matmulNbitsLutGemvConfig(matmul_lut::Phase::Decode, static_cast<int>(M),
                                    static_cast<int>(N), static_cast<int>(K),
                                    static_cast<int>(bs), zp != nullptr);
    if (lut >= 0) {
        gemv_cache[key] = lut;
        return lut;
    }

    int best = tuneGemvConfig(stream, A, B, sc, zp, bi, out,
                               M, N, K, batch, bs, col_major);
    gemv_cache[key] = best;

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] GEMV cache: stored key=\"%s\" -> config[%d] "
        "(cache size=%zu)\n",
        key.c_str(), best, gemv_cache.size());

    return best;
}

/* -----------------------------------------------------------------------
 * M-blocked GEMV autotune + dispatch (small M: 1 < M < kWmmaMinM)
 *
 * WHY: the plain GEMV launches grid(N/TILE_N, M, batch), i.e. one threadblock
 * per output row, so an M-row call streams the whole packed weight M times.
 * Measured on gfx1151 with a 311 MB lm_head (4096x151936, int4, block 32), the
 * per-token cost is flat at 1.52-1.56 ms for every M in 2..7 while aggregate
 * traffic sits at ~201 GB/s of a ~256 GB/s bus: the kernel is bandwidth-bound
 * on a weight it re-reads once per row. Weights smaller than the 32 MB
 * Infinity Cache (e.g. a 25 MB MLP projection) hide most of it, which is why
 * this only shows up on the widest matmuls -- and in real decode, where the
 * cache is being swept by the rest of the layer, it shows up on all of them.
 *
 * TILE_M > 1 gives one block several rows so the B load is amortised: traffic
 * drops from M x weight to 1 x weight, and A (M*K*2 bytes, tens of KB) is
 * re-read instead, which is cache-resident. This is the same reuse a GEMM gets
 * from its M tile, without WMMA's requirement that M fill a 16-row tile.
 *
 * TILE_M is autotuned rather than fixed, because the traffic-optimal choice is
 * not the fastest one: a larger TILE_M cuts weight traffic but costs registers
 * (partial[TILE_M][TILE_N]) and parallelism (grid.y shrinks), and rows past M
 * are computed and discarded, so tile_m=8 at M=4 wastes half its arithmetic.
 * TILE_M*TILE_N is capped at 32, and TILE_M=1 is kept in the table so the tuner
 * can always fall back to per-row behaviour.
 *
 * Measured on a 4096x151936 lm_head at M=4 (isolated, 512 threads): tile_m=1 is
 * 6.54 ms, and every spill-free tile_m=8 config lands at 3.77-3.88 ms whatever
 * the thread count -- a flat plateau at ~82 GB/s of weight read once, against
 * ~48 GB/s read four times. The configs that still spill (tile_n>=8 with
 * tile_m=2, tile_n=16 with tile_m=2) remain 6-10x slower and the tuner avoids
 * them; check with -Rpass-analysis=kernel-resource-usage before adding shapes.
 * ----------------------------------------------------------------------- */

// Default ON; set HIPDNN_EP_MATMUL_SMALLM=0 to fall back to the per-row path.
//
// This was default-off for as long as tile_m > 1 was slower than the tile_m = 1
// path it was meant to beat -- by 5-12x, which looked like register pressure but
// was not. The cause was `if (tm >= rows) break;` in the row loop: a
// data-dependent exit makes the trip count dynamic, so the loop is no longer a
// compile-time unroll, partial[tm][tn] gets a runtime index, and the whole
// accumulator tile is forced to scratch. The compiler reported it plainly once
// asked (-Rpass-analysis=kernel-resource-usage): 192 VGPRs and 1024-2264 bytes
// of scratch per lane for every tile_m > 1 config, against 165 and zero for
// tile_m = 1. Predicating the row bound instead of branching on it, and
// quartering the A window so the unrolled row loop stops holding TILE_M copies
// of it, removes the scratch entirely for the tile shapes that matter.
//
// What it buys, measured on a 4096x151936 lm_head at M=4: 6.54 ms -> 3.79 ms
// isolated (1.73x), and on a full Qwen3-8B verify call 99.2 -> 94.4 ms with
// v/step 2.72 -> 2.60. The end-to-end gain is much smaller than the isolated one
// because the int4 kernel only carries about half this model's matmul traffic;
// the rest is int8, which has no M-blocking (see matmul_nbits_gemv_kernel_i8).
static bool gemvMBlockedEnabled() {
    static const bool enabled = [] {
#ifdef _WIN32
        // Static-CRT DLLs cannot see the host process environment through
        // getenv; go to Win32 directly (same reason as debug_log.h).
        char buf[8];
        unsigned long n = GetEnvironmentVariableA(
            "HIPDNN_EP_MATMUL_SMALLM", buf, sizeof(buf));
        return !(n > 0 && buf[0] == '0');
#else
        const char* v = getenv("HIPDNN_EP_MATMUL_SMALLM");
        return !(v && v[0] == '0');
#endif
    }();
    return enabled;
}

// M at or above which int4 dispatch prefers WMMA over the col-major GEMV, used
// when the tier is not tuned (see preferWmmaTier). HIPDNN_EP_MATMUL_WMMA_MIN_M
// pins it to a fixed value and disables tuning, which is how the per-shape
// crossovers quoted at preferWmmaTier were measured in the first place.
// Clamped to [1, kTierTuneMaxM] so a bad value degrades to a valid tier.
static constexpr int kWmmaMinMDefault = 8;

// Widest M whose tier is decided by measurement. Above this WMMA always wins
// and is not worth timing against: GEMV's cost grows linearly in M without
// bound (it re-reads the weight per row) while WMMA's is flat per row-tile, so
// the gap only widens. The cap also keeps tuning affordable -- one GEMV launch
// on a 311 MB lm_head costs ~1.55 ms per row, so timing it at a prefill M of
// 16k would take ~25 s per launch.
static constexpr int kTierTuneMaxM = 64;

// -1 when unset, meaning "tune the tier instead of using a fixed cutoff".
static int wmmaMinMOverride() {
    static const int m = [] {
#ifdef _WIN32
        // Static-CRT DLLs cannot see the host process environment through
        // getenv; go to Win32 directly (same reason as debug_log.h).
        char buf[16];
        unsigned long n = GetEnvironmentVariableA(
            "HIPDNN_EP_MATMUL_WMMA_MIN_M", buf, sizeof(buf));
        if (n == 0 || n >= sizeof(buf)) return -1;
        int v = atoi(buf);
#else
        const char* s = getenv("HIPDNN_EP_MATMUL_WMMA_MIN_M");
        if (!s) return -1;
        int v = atoi(s);
#endif
        if (v < 1 || v > kTierTuneMaxM) return -1;
        return v;
    }();
    return m;
}

static int wmmaMinM() {
    const int ov = wmmaMinMOverride();
    return ov > 0 ? ov : kWmmaMinMDefault;
}

// Whether the WMMA-vs-GEMV tier is decided by measurement rather than by the
// fixed kWmmaMinM cutoff.
//
// Timing both families is a runtime sweep, and it has no offline-LUT
// representation (matmul_nbits_autotune.fbs answers with a tile geometry, not
// with a family), so leaving it on by default would make normal execution pay a
// mandatory probe on the first call of every new (M,N,K,gs,zp,bias) a model
// produces. It is therefore confined to online mode -- the same lever that
// governs every other sweep in this file. In lookup mode the cutoff decides,
// which is the heuristic the crossover table at preferWmmaTier validates.
//
//   HIPDNN_EP_MATMUL_TIER_TUNE=1  opt a lookup-mode process back in
//   HIPDNN_EP_MATMUL_TIER_TUNE=0  off in either mode
//   HIPDNN_EP_MATMUL_WMMA_MIN_M   pins the cutoff, which also switches it off
static bool wmmaTierTuningEnabled() {
    if (wmmaMinMOverride() > 0) return false;
    // -1 unset, 0 off, 1 on.
    static const int lever = [] {
#ifdef _WIN32
        char buf[8];
        unsigned long n = GetEnvironmentVariableA(
            "HIPDNN_EP_MATMUL_TIER_TUNE", buf, sizeof(buf));
        if (n == 0 || n >= sizeof(buf)) return -1;
        return buf[0] == '0' ? 0 : 1;
#else
        const char* v = getenv("HIPDNN_EP_MATMUL_TIER_TUNE");
        if (!v || v[0] == '\0') return -1;
        return v[0] == '0' ? 0 : 1;
#endif
    }();
    if (lever >= 0) return lever == 1;
    return !matmulNbitsLutLookupEnabled();
}

struct GemvMConfig {
    int threads;
    int tile_n;
    int tile_m;
};

/* -----------------------------------------------------------------------
 * Candidate selection shared by the three small-M tables (int4, dp4a, int8)
 *
 * Weight reads per call: grid.y = ceil(M/tile_m) threadblocks each stream the
 * whole packed weight, so tile_m is the traffic multiplier and nothing else in
 * the config changes it. Only configs that achieve the minimum are considered.
 *
 * WHY restrict instead of letting the measurement decide: a tuning pass times
 * launches close together on one weight, so from the second launch on it is
 * resident in the 32 MB Infinity Cache, where re-reading it per row is nearly
 * free. That makes the measurement blind to precisely the quantity that
 * dominates a real forward pass, where every layer's weight arrives cold from
 * DRAM. Measured in-model at M=4 on a 12288x4096 layer: the unrestricted
 * tuner's pick costs 41.0 ms against 36.3 ms for a minimum-traffic config, and
 * 58.5 ms for the tile_m=1 config a warm ranking prefers. Comparisons *within*
 * one traffic class are still latency comparisons, which the timing does
 * handle, so the measurement keeps its job of choosing threads and tile_n --
 * it just no longer gets to choose traffic.
 *
 * Keeping every candidate in one traffic class is also why the sweep below
 * passes nullptr for timeConfigPeak's eviction buffer: all candidates move the
 * same bytes, so there is nothing for a cold probe to expose, and the 64 MB
 * memset per timed launch would only add noise. The M==1 tuners, which do
 * compare across traffic classes, still evict.
 * ----------------------------------------------------------------------- */
struct GemvMCandidates {
    int ids[64];
    int count;
    int heuristic;   // -1 when no config in the table fits the shape
};

static GemvMCandidates gemvMCandidates(const GemvMConfig* table, int n,
                                       int64_t M, int64_t N) {
    GemvMCandidates c{};
    c.count = 0;
    c.heuristic = -1;
    if (n > 64) n = 64;

    int min_reads = 1 << 30;
    for (int cid = 0; cid < n; cid++) {
        // A tile wider than N only adds bounds-checked lanes.
        if (table[cid].tile_n > N) continue;
        const int reads =
            static_cast<int>((M + table[cid].tile_m - 1) / table[cid].tile_m);
        if (reads < min_reads) min_reads = reads;
    }

    long long best_rank = -1;
    for (int cid = 0; cid < n; cid++) {
        if (table[cid].tile_n > N) continue;
        // A tile taller than M is *not* excluded: at M=3 only tile_m=4 reads the
        // weight once, and at M=5..7 only tile_m=8 does. The rows beyond M are
        // clamped and discarded at the store, so the cost is wasted FMAs against
        // an already-loaded weight -- which is the cheap half of this kernel.
        if ((M + table[cid].tile_m - 1) / table[cid].tile_m > min_reads)
            continue;
        c.ids[c.count++] = cid;

        /* Heuristic pick, for lookup mode (see getOrTuneGemvMConfig).
         *
         * Fitted to the sweep rather than argued from the hardware model,
         * which is the second thing tried here: the first was argued, ranked
         * candidates by outstanding loads, and lost.
         *
         *   tile_m   smallest that still reads the weight once (the filter
         *            above already restricts to those)
         *   tile_n   4 only when tile_m is 4 and N leaves room; 2 otherwise.
         *            tile_m and tile_n bound the same partial[][] accumulator,
         *            so tile_m is what decides how much is left across N, and
         *            narrow N cannot fill a wide tile either way.
         *   threads  64. Not a fitted threshold: across the 133 measured
         *            points the sweep picks 64 in all but seven, and no
         *            k_steps threshold separating the exceptions survives the
         *            held-out model.
         *
         * Keying tile_n off tile_m rather than off M matters only at M>=5, and
         * is why this rule is not the one first written. M picks tile_m
         * (M<=2 -> 2, 3..4 -> 4, 5..7 -> 8), so while the fit only reached M=4
         * the two were the same variable and "tile_n=4 above M=2" looked
         * right. At M=5..7, which all force tile_m=8, it asks for
         * partial[8][4] and spills: measured 2.35x at M=5 on 5120x6144 uint4
         * and 2.2x on 17408x5120, against the tile_n=2 the sweep picks.
         *
         * Scored per shape against the sweep's own winner and weighted by how
         * many nodes of that shape the graph runs, since a projection this
         * gets wrong runs once per layer while the lm_head runs once per
         * token -- an earlier rule that looked good unweighted lost 22% of
         * Qwen3.8-27B's k=1 throughput to one 85 us miss on a 64-node shape.
         * Three sets, ranked by the worst rather than the mean, because the
         * rule this replaces passed on a mean: Qwen3.8-27B and the held-out
         * Qwen3.5-9B in-model on the dp4a table, and Qwen3.8-27B on the uint4
         * table, a different kernel with its own register pressure and where
         * the tile_m=8 spill shows up largest. Weighted regret is
         * 1.13x / 1.23x / 1.08x against 1.14x / 1.51x / 1.59x.
         *
         * The wide end of the table stays excluded on hardware grounds:
         * threads=512 tile_n=16 exceeds the register file (see the comment on
         * those rows), and any rule that ranks by outstanding loads picks
         * exactly those -- measured at 1.6x-2.1x worse at M=2..7. */
        const int want_tile_n =
            ((table[cid].tile_m == 4 || table[cid].tile_m == 3) && N > 1024) ? 4 : 2;
        constexpr int kWantThreads = 64;
        const int d_tile_n = table[cid].tile_n > want_tile_n
                                 ? table[cid].tile_n - want_tile_n
                                 : want_tile_n - table[cid].tile_n;
        const int d_threads = table[cid].threads > kWantThreads
                                  ? table[cid].threads - kWantThreads
                                  : kWantThreads - table[cid].threads;
        // Lower is better here, so it is negated into the same
        // higher-is-better comparison the loop already uses.
        const long long rank = -((static_cast<long long>(table[cid].tile_m) << 32) +
                                 (static_cast<long long>(d_tile_n) << 16) +
                                 d_threads);
        if (c.heuristic < 0 || rank > best_rank) {
            best_rank = rank;
            c.heuristic = cid;
        }
    }
    return c;
}

// Three parameters, and the one that turned out to dominate is not tile shape:
//
//   threads * tile_n  outstanding B loads per block. This kernel is memory-
//                     LATENCY bound, not occupancy bound, so what matters is
//                     how many loads are in flight. The pre-existing col-major
//                     tune picks threads=512 tile_n=16 for a 4096x151936
//                     lm_head even though K/32 = 128 leaves 3 of 4 threads with
//                     no K work at all; a table capped at 256 threads measured
//                     17-23 ms against that config's 6.3 ms.
//   tile_m            amortises the weight read across rows (traffic ~ 1/tile_m)
//   tile_n            amortises the activation window across columns: each
//                     k-step issues 32 scalar fp16 A loads per row against
//                     tile_m * tile_n * 32 FMAs
//
// So the table sweeps threads widely and keeps tile_m * tile_n in the 16-32
// band, which bounds partial[][]. tile_m = 1 is retained so the tuner can
// always fall back to per-row behaviour.
static constexpr GemvMConfig kGemvMConfigs[] = {
    // tile_m=2 is deliberately narrow (tile_n 2 and 4, not 8 and 16). The wide
    // pairings are the ones that still spill -- 476 bytes/lane at tile_n=8, 1124
    // at tile_n=16 -- so the tuner could never use them, and without a spill-free
    // tile_m=2 its only read-once options at M=2 were tile_m=4 and 8, which
    // compute two to four times the rows they need. That cost 5% at M=2.
    {  64,  8, 1}, {  64, 16, 1}, {  64,  2, 2}, {  64,  4, 2},
    {  64,  4, 4}, {  64,  8, 4}, {  64,  2, 8}, {  64,  4, 8},
    { 128,  8, 1}, { 128, 16, 1}, { 128,  2, 2}, { 128,  4, 2},
    { 128,  4, 4}, { 128,  8, 4}, { 128,  2, 8}, { 128,  4, 8},
    { 256,  8, 1}, { 256, 16, 1}, { 256,  2, 2}, { 256,  4, 2},
    { 256,  4, 4}, { 256,  8, 4}, { 256,  2, 8}, { 256,  4, 8},
    { 512,  8, 1}, { 512, 16, 1}, { 512,  2, 2}, { 512,  4, 2},
    { 512,  4, 4}, { 512,  8, 4}, { 512,  2, 8}, { 512,  4, 8},
    {1024,  8, 1}, {1024, 16, 1}, {1024,  2, 2}, {1024,  4, 2},
    {1024,  4, 4}, {1024,  8, 4}, {1024,  2, 8}, {1024,  4, 8},
    // Wide-tile_n M-blocked variants, appended so the ids above keep meaning
    // (the on-disk tune cache stores ids). Rationale: once the tuner is
    // restricted to one traffic class, what separates candidates is how many B
    // loads are in flight -- threads * tile_n -- and the widest M-blocked tile
    // the table offered was tile_n=8. A read-once tile_m=4 config reaches only
    // ~55 GB/s on a 12288x4096 layer where the tile_m=1 config reaches ~138,
    // which is the signature of too few outstanding loads, not of traffic.
    // These may exceed the register file and spill; that is safe to offer,
    // because within a single traffic class the back-to-back timing below is a
    // valid latency comparison and will simply not pick them.
    {  64, 16, 4}, { 128, 16, 4}, { 256, 16, 4}, { 512, 16, 4},
    {  64,  8, 8}, { 128,  8, 8}, { 256,  8, 8}, { 512,  8, 8},
};
static constexpr int kNumGemvMConfigs =
    static_cast<int>(sizeof(kGemvMConfigs) / sizeof(kGemvMConfigs[0]));

static void launchGemvMConfig(
    int config_id, hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const uint8_t* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs)
{
    auto& c = kGemvMConfigs[config_id];
    dim3 grid(static_cast<unsigned>((N + c.tile_n - 1) / c.tile_n),
              static_cast<unsigned>((M + c.tile_m - 1) / c.tile_m),
              1);
    dim3 block(c.threads);

    // COL_MAJOR, not row-major. Measured at 512 threads / tile_n 16 / tile_m 1
    // on a 4096x151936 lm_head at M=4, the row-major instantiation of this same
    // kernel costs 11.6 ms against the col-major one's 6.3 ms -- 1.85x, for
    // identical tiling and B indexing. Row-major looked preferable on paper
    // (no A/C transposes, uint8 zero points instead of a nibble->fp16 pass) but
    // it loses far more than those cost, so M-blocking is layered on top of the
    // layout that is actually fast.
#define GEMV_M_CASE(ID, BS, TN, TM)                                            \
    case ID:                                                                   \
        hipLaunchKernelGGL(                                                    \
            HIP_KERNEL_NAME(matmul_nbits_gemv_kernel<BS, TN, true, TM>),        \
            grid, block, 0, stream, A, B, sc, zp, bi, out, M, N, K, bs);        \
        break

#define GEMV_M_BLOCK(BASE, BS)                                                  \
    GEMV_M_CASE(BASE + 0, BS,  8, 1); GEMV_M_CASE(BASE + 1, BS, 16, 1);         \
    GEMV_M_CASE(BASE + 2, BS,  2, 2); GEMV_M_CASE(BASE + 3, BS,  4, 2);         \
    GEMV_M_CASE(BASE + 4, BS,  4, 4); GEMV_M_CASE(BASE + 5, BS,  8, 4);         \
    GEMV_M_CASE(BASE + 6, BS,  2, 8); GEMV_M_CASE(BASE + 7, BS,  4, 8)

    switch (config_id) {
        GEMV_M_BLOCK( 0,   64);
        GEMV_M_BLOCK( 8,  128);
        GEMV_M_BLOCK(16,  256);
        GEMV_M_BLOCK(24,  512);
        GEMV_M_BLOCK(32, 1024);
        GEMV_M_CASE(40,   64, 16, 4); GEMV_M_CASE(41,  128, 16, 4);
        GEMV_M_CASE(42,  256, 16, 4); GEMV_M_CASE(43,  512, 16, 4);
        GEMV_M_CASE(44,   64,  8, 8); GEMV_M_CASE(45,  128,  8, 8);
        GEMV_M_CASE(46,  256,  8, 8); GEMV_M_CASE(47,  512,  8, 8);
        default: break;
    }
#undef GEMV_M_BLOCK
#undef GEMV_M_CASE
}

static int tuneGemvMConfig(
    hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const uint8_t* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs)
{
    const GemvMCandidates cand =
        gemvMCandidates(kGemvMConfigs, kNumGemvMConfigs, M, N);
    // 512 threads, tile_n 16, tile_m 1: launchable for any shape this kernel
    // reaches, so it is what an empty candidate set degrades to.
    int best_id = cand.heuristic >= 0 ? cand.heuristic : 25;
    if (cand.count == 0) return best_id;

    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0);
    hipEventCreate(&ev1);

    // Same methodology as the M==1 tuners above, and for the same reason: this
    // APU boosts cold and throttles under sustained load, so candidates have to
    // be judged at one settled clock and by their least-throttled sample, or
    // the ranking follows table position instead of speed.
    constexpr int WARMUP = 3;
    constexpr int ITERS  = 5;
    constexpr int kFloorIters = 15;  // extra iters for sub-0.1ms configs

    settleClock(ev0, ev1, stream, [&]{
        launchGemvMConfig(cand.ids[0], stream, A, B, sc, zp, bi, out,
                          M, N, K, batch, bs);
    });

    float best_ms = 1e30f;
    for (int i = 0; i < cand.count; i++) {
        const int cid = cand.ids[i];
        // nullptr evict: one traffic class, see gemvMCandidates.
        float cfg_best_ms = timeConfigPeak(ev0, ev1, stream, WARMUP, ITERS,
                                           kFloorIters, 0.1f, nullptr, [&]{
            launchGemvMConfig(cid, stream, A, B, sc, zp, bi, out,
                              M, N, K, batch, bs);
        });

        CUSTOM_KERNELS_DEBUG_LOG(
            "[custom_kernels]   configM[%2d] threads=%3d tile_n=%d tile_m=%d "
            ": %.4f ms\n",
            cid, kGemvMConfigs[cid].threads, kGemvMConfigs[cid].tile_n,
            kGemvMConfigs[cid].tile_m, cfg_best_ms);

        if (cfg_best_ms < best_ms) {
            best_ms = cfg_best_ms;
            best_id = cid;
        }
    }

    hipEventDestroy(ev0);
    hipEventDestroy(ev1);

    CUSTOM_KERNELS_DEBUG_LOG(
        "[custom_kernels] GEMV-M autotune: M=%lld N=%lld K=%lld bs=%lld -> "
        "best configM[%d] threads=%d tile_n=%d tile_m=%d (%.4f ms/iter, "
        "heuristic was configM[%d])\n",
        (long long)M, (long long)N, (long long)K, (long long)bs,
        best_id, kGemvMConfigs[best_id].threads,
        kGemvMConfigs[best_id].tile_n, kGemvMConfigs[best_id].tile_m,
        best_ms, cand.heuristic);

    return best_id;
}

static std::unordered_map<std::string, int> gemv_m_cache;
static std::mutex gemv_m_tune_mutex;

// HIPDNN_EP_MATMUL_SMALLM_CFG=<id> pins the config, bypassing both the
// heuristic and the autotune, so a candidate can be evaluated in a real forward
// pass rather than in the conditions a tuning pass measures in.
static int gemvMConfigOverride() {
    static const int cfg = [] {
#ifdef _WIN32
        char buf[16];
        unsigned long n = GetEnvironmentVariableA(
            "HIPDNN_EP_MATMUL_SMALLM_CFG", buf, sizeof(buf));
        if (n == 0 || n >= sizeof(buf)) return -1;
        return atoi(buf);
#else
        const char* v = getenv("HIPDNN_EP_MATMUL_SMALLM_CFG");
        return v ? atoi(v) : -1;
#endif
    }();
    return cfg;
}

static int getOrTuneGemvMConfig(
    hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const uint8_t* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs)
{
    const int forced = gemvMConfigOverride();
    if (forced >= 0 && forced < kNumGemvMConfigs &&
        kGemvMConfigs[forced].tile_m <= M)
        return forced;

    /* Lookup mode -- the default -- answers from gemvMCandidates' heuristic and
     * never sweeps. The M-blocked tables have no offline-LUT representation
     * (matmul_nbits_autotune.fbs stores a (threads, tile_n) GemvAnswer with no
     * tile_m field, and no sweep tool emits rows for them), so a sweep on this
     * path is unconditional: it would fire on the first call of every new
     * (M,N,K,bs) a model produces, inside the inference the user is timing.
     * Online mode (HIPDNN_MATMUL_AUTOTUNE_MODE=online, or the
     * matmul_autotune_mode provider option) opts into the sweep, which is how
     * the heuristic is validated and how new tile shapes are evaluated. */
    if (matmulNbitsLutLookupEnabled()) {
        const GemvMCandidates cand =
            gemvMCandidates(kGemvMConfigs, kNumGemvMConfigs, M, N);
        return cand.heuristic >= 0 ? cand.heuristic : 25;
    }

    std::string key = std::to_string(M) + "_" + std::to_string(N) + "_" +
                      std::to_string(K) + "_" + std::to_string(bs) + "_" +
                      (zp != nullptr ? "1" : "0");

    std::lock_guard<std::mutex> lock(gemv_m_tune_mutex);

    auto it = gemv_m_cache.find(key);
    if (it != gemv_m_cache.end())
        return it->second;

    int best = tuneGemvMConfig(stream, A, B, sc, zp, bi, out,
                               M, N, K, batch, bs);
    gemv_m_cache[key] = best;

    return best;
}

/* -----------------------------------------------------------------------
 * W4A8 dp4a GEMV Autotune + dispatch (M >= 1, K%32==0)
 *
 * Reuses kGemvConfigs + the tune-cache mechanics; a separate cache is kept
 * because the dp4a kernel's per-config ranking differs from the fp path
 * (integer dot vs float FMA changes the occupancy/latency tradeoff).
 * ----------------------------------------------------------------------- */

template <typename ZpT = uint8_t>
static void launchDp4aConfig(
    int config_id, hipStream_t stream,
    const int8_t* a_qb, const float* a_scale,
    const uint8_t* B, const __half* sc, const ZpT* zp,
    const __half* bi, __half* out,
    int64_t N, int64_t K, int64_t bs)
{
    auto& c = kGemvConfigs[config_id];
    dim3 grid(static_cast<unsigned>((N + c.tile_n - 1) / c.tile_n), 1u, 1u);
    dim3 block(c.threads);

#define DP4A_CASE(ID, BS, TN) \
    case ID: \
        hipLaunchKernelGGL( \
            HIP_KERNEL_NAME(matmul_nbits_gemv_dp4a_kernel<BS, TN, 1, ZpT>), \
            grid, block, 0, stream, a_qb, a_scale, B, sc, zp, bi, out, \
            1, N, K, bs); \
        break

    switch (config_id) {
        DP4A_CASE( 0,  32,  1);  DP4A_CASE( 1,  32,  2);
        DP4A_CASE( 2,  32,  4);  DP4A_CASE( 3,  32,  8);
        DP4A_CASE( 4,  64,  1);  DP4A_CASE( 5,  64,  2);
        DP4A_CASE( 6,  64,  4);  DP4A_CASE( 7,  64,  8);
        DP4A_CASE( 8,  64, 16);
        DP4A_CASE( 9, 128,  1);  DP4A_CASE(10, 128,  2);
        DP4A_CASE(11, 128,  4);  DP4A_CASE(12, 128,  8);
        DP4A_CASE(13, 128, 16);
        DP4A_CASE(14, 256,  1);  DP4A_CASE(15, 256,  2);
        DP4A_CASE(16, 256,  4);  DP4A_CASE(17, 256,  8);
        DP4A_CASE(18, 256, 16);
        DP4A_CASE(19, 512,  1);  DP4A_CASE(20, 512,  2);
        DP4A_CASE(21, 512,  4);  DP4A_CASE(22, 512,  8);
        DP4A_CASE(23, 512, 16);
        DP4A_CASE(24, 1024,  1); DP4A_CASE(25, 1024,  2);
        DP4A_CASE(26, 1024,  4); DP4A_CASE(27, 1024,  8);
        DP4A_CASE(28, 1024, 16);
        default: break;
    }
#undef DP4A_CASE
}

// ---------------------------------------------------------------------------
// Cold, burst-timed probing for the M=1 dp4a GEMV autotune.
//
// Two things made the old min-of-5 single-launch probe rank this kernel wrong.
//
// The weight was warm: every B up to 32 MB sits in the Infinity Cache after the
// first launch, and a decode step never sees it that way (see the cold-probing
// note above tuneGemvConfig). The memset eviction used there is no cure for
// this kernel: it leaves the cache full of dirty lines whose write-back competes
// with the timed kernel's reads, inflating readings 1.2-2.3x by a config-
// dependent amount. On Llama-3.1-8B it picked configs 10-67% slower in-model.
// What a decode step actually sees is a cache full of *clean* lines of other
// weights, which is what rotating over copies of B reproduces.
//
// And a single event-bracketed launch of a 10-40 us kernel is mostly event and
// launch jitter; the min over a handful of them selects for that jitter (and
// for the sub-physical readings the GQA tuner guards against). Bursts of ~0.5 ms
// of back-to-back launches amortize it, and the median of several bursts
// rejects outliers either way.
//
// Measured against in-model kernel durations of the five Llama-3.1-8B shapes
// over 10 sweeps: warm probing picked 64x1 for gate/up (7% slower in-model),
// this probe's picks are within 1% of the in-model best for every shape, and
// its run-to-run spread is ~1% versus ~2-3%. The K/V projection's shipped row,
// 32x2, ran 1.78x slower than 128x1 in-model (0.6 ms per token).
// HIPDNN_EP_MATMUL_TUNE_COLD=0 drops the rotation (one copy, warm) as the A/B
// control; the burst estimator stays.
// ---------------------------------------------------------------------------

// The rotation set's total footprint, well past gfx1151's 32 MB cache so that a
// copy is evicted long before the cycle comes back to it.
static constexpr size_t kGemvRotationBytes = 192u << 20;
// A weight this large evicts itself between consecutive launches; no copies.
static constexpr size_t kGemvRotationSelfColdBytes = 64u << 20;

// Device copies of a GEMV's weight-side operands (B, scales, zero points),
// laid out back to back in one allocation. With one copy (warm probing, a
// weight that is already cold, or a failed allocation) the caller's own
// buffers are used.
class GemvWeightRotation {
public:
    GemvWeightRotation(hipStream_t stream,
                       const uint8_t* B, size_t b_bytes,
                       const __half* sc, size_t sc_bytes,
                       const uint8_t* zp, size_t zp_bytes)
        : B_(B), sc_(sc), zp_(zp),
          sc_off_(align(b_bytes)), zp_off_(align(sc_off_ + sc_bytes)),
          slot_(align(zp_off_ + zp_bytes)) {
        if (!gemvTuneColdEnabled() || slot_ >= kGemvRotationSelfColdBytes)
            return;
        int want = (int)((kGemvRotationBytes + slot_ - 1) / slot_);
        while (want > 1 && hipMalloc(&buf_, want * slot_) != hipSuccess) {
            (void)hipGetLastError();
            buf_ = nullptr;
            want /= 2;
        }
        if (!buf_) return;
        copies_ = want;
        hipMemcpyAsync(buf_, B, b_bytes, hipMemcpyDeviceToDevice, stream);
        hipMemcpyAsync(buf_ + sc_off_, sc, sc_bytes, hipMemcpyDeviceToDevice, stream);
        if (zp) hipMemcpyAsync(buf_ + zp_off_, zp, zp_bytes,
                               hipMemcpyDeviceToDevice, stream);
        for (int have = 1; have < copies_; have *= 2) {
            const int n = std::min(have, copies_ - have);
            hipMemcpyAsync(buf_ + have * slot_, buf_, n * slot_,
                           hipMemcpyDeviceToDevice, stream);
        }
        hipStreamSynchronize(stream);
    }
    ~GemvWeightRotation() { if (buf_) (void)hipFree(buf_); }
    GemvWeightRotation(const GemvWeightRotation&) = delete;
    GemvWeightRotation& operator=(const GemvWeightRotation&) = delete;

    int copies() const { return copies_; }

    void get(int i, const uint8_t*& B, const __half*& sc, const uint8_t*& zp) const {
        if (!buf_) { B = B_; sc = sc_; zp = zp_; return; }
        const uint8_t* p = buf_ + (size_t)(i % copies_) * slot_;
        B  = p;
        sc = reinterpret_cast<const __half*>(p + sc_off_);
        zp = zp_ ? p + zp_off_ : nullptr;
    }

private:
    static size_t align(size_t n) { return (n + 255) & ~size_t(255); }
    const uint8_t* B_;
    const __half* sc_;
    const uint8_t* zp_;
    size_t sc_off_, zp_off_, slot_;
    uint8_t* buf_ = nullptr;
    int copies_ = 1;
};

// Per-launch time of `launch(i)` (i = rotation index): a 3-launch probe sizes
// the bursts to ~kBurstMs, then the median over kBursts per-launch averages.
// Readings below half the probe are timer glitches, not durations.
template <typename LaunchFn>
static float timeConfigRotated(hipEvent_t ev0, hipEvent_t ev1, hipStream_t stream,
                               int copies, LaunchFn&& launch) {
    constexpr float kBurstMs = 0.5f;
    constexpr int kBursts = 5;
    constexpr int kProbe = 3;
    constexpr int kMaxIters = 256;
    int idx = 0;
    for (int w = 0; w < std::min(copies, 4); w++) launch(idx++);

    hipEventRecord(ev0, stream);
    for (int i = 0; i < kProbe; i++) launch(idx++);
    hipEventRecord(ev1, stream);
    hipEventSynchronize(ev1);
    float probe = 0.0f;
    hipEventElapsedTime(&probe, ev0, ev1);
    probe /= kProbe;
    const int iters = probe > 0.0f
        ? std::max(1, std::min(kMaxIters, (int)(kBurstMs / probe))) : 16;

    float s[kBursts];
    int n = 0;
    for (int b = 0; b < kBursts; b++) {
        hipEventRecord(ev0, stream);
        for (int i = 0; i < iters; i++) launch(idx++);
        hipEventRecord(ev1, stream);
        hipEventSynchronize(ev1);
        float ms = 0.0f;
        hipEventElapsedTime(&ms, ev0, ev1);
        ms /= iters;
        if (ms > probe * 0.5f) s[n++] = ms;
    }
    if (n == 0) return probe;
    std::sort(s, s + n);
    return s[n / 2];
}

template <typename ZpT = uint8_t>
static int tuneDp4aConfig(
    hipStream_t stream,
    const int8_t* a_qb, const float* a_scale,
    const uint8_t* B, const __half* sc, const ZpT* zp,
    const __half* bi, __half* out,
    int64_t N, int64_t K, int64_t bs)
{
    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0);
    hipEventCreate(&ev1);
    float best_ms = 1e30f;
    int   best_id = 9;  // 128x1 default
    const auto t_start = std::chrono::steady_clock::now();

    const int64_t k_blocks = (K + bs - 1) / bs;
    const GemvWeightRotation rot(
        stream, B, (size_t)N * k_blocks * (bs / 2),
        sc, (size_t)N * k_blocks * sizeof(__half),
        reinterpret_cast<const uint8_t*>(zp),
        zp ? (size_t)N * k_blocks * sizeof(ZpT) : 0);

    settleClock(ev0, ev1, stream, [&]{
        launchDp4aConfig<ZpT>(best_id, stream, a_qb, a_scale, B, sc, zp, bi,
                              out, N, K, bs);
    });

    for (int cid = 0; cid < kNumGemvConfigs; cid++) {
        float cfg_best_ms = timeConfigRotated(ev0, ev1, stream, rot.copies(),
                                              [&](int i) {
            const uint8_t* Bi; const __half* sci; const uint8_t* zpi;
            rot.get(i, Bi, sci, zpi);
            launchDp4aConfig<ZpT>(cid, stream, a_qb, a_scale, Bi, sci,
                                  reinterpret_cast<const ZpT*>(zpi), bi, out,
                                  N, K, bs);
        });

        MATMUL_NBITS_AUTOTUNE_LOG(
            "[custom_kernels]   dp4a config[%2d] threads=%3d tile_n=%d : %.5f ms\n",
            cid, kGemvConfigs[cid].threads, kGemvConfigs[cid].tile_n,
            cfg_best_ms);

        if (cfg_best_ms < best_ms) { best_ms = cfg_best_ms; best_id = cid; }
    }
    hipEventDestroy(ev0);
    hipEventDestroy(ev1);

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] GEMV-dp4a autotune: N=%lld K=%lld bs=%lld zp=%s -> "
        "best config[%d] threads=%d tile_n=%d (%.5f ms/iter; %d weight copies, "
        "tuned in %.0f ms)\n",
        (long long)N, (long long)K, (long long)bs, zp ? "yes" : "no",
        best_id, kGemvConfigs[best_id].threads,
        kGemvConfigs[best_id].tile_n, best_ms, rot.copies(),
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count());

    return best_id;
}

static std::unordered_map<std::string, int> dp4a_cache;
static std::mutex dp4a_tune_mutex;

static int dp4aEnvInt(const char* name, int fallback) {
#ifdef _WIN32
    char buf[16];
    unsigned long n = GetEnvironmentVariableA(name, buf, sizeof(buf));
    if (n == 0 || n >= sizeof(buf)) return fallback;
    return atoi(buf);
#else
    const char* v = getenv(name);
    return v ? atoi(v) : fallback;
#endif
}

// HIPDNN_EP_MATMUL_DP4A_CFG=<id> pins the single-row dp4a config (an index into
// kGemvConfigs) for every shape, bypassing LUT and autotune, so a candidate's
// in-model duration can be measured; HIPDNN_EP_MATMUL_SMALLM_CFG is the M>1 analog.
static int dp4aConfigOverride() {
    static const int cfg = [] {
#ifdef _WIN32
        char buf[16];
        unsigned long n = GetEnvironmentVariableA(
            "HIPDNN_EP_MATMUL_DP4A_CFG", buf, sizeof(buf));
        if (n == 0 || n >= sizeof(buf)) return -1;
        const int v = atoi(buf);
#else
        const char* s = getenv("HIPDNN_EP_MATMUL_DP4A_CFG");
        if (!s) return -1;
        const int v = atoi(s);
#endif
        return (v >= 0 && v < kNumGemvConfigs) ? v : -1;
    }();
    return cfg;
}

template <typename ZpT = uint8_t>
static int getOrTuneDp4aConfig(
    hipStream_t stream,
    const int8_t* a_qb, const float* a_scale,
    const uint8_t* B, const __half* sc, const ZpT* zp,
    const __half* bi, __half* out,
    int64_t N, int64_t K, int64_t bs)
{
    const int forced = dp4aConfigOverride();
    if (forced >= 0) return forced;

    std::string key = std::to_string(N) + "_" + std::to_string(K) + "_" +
                      std::to_string(bs) + "_" +
                      (zp ? (sizeof(ZpT) == 2 ? "2" : "1") : "0");

    std::lock_guard<std::mutex> lock(dp4a_tune_mutex);
    auto it = dp4a_cache.find(key);
    if (it != dp4a_cache.end())
        return it->second;

    // Keyed as DecodeDp4a, not Decode: this kernel ranks kGemvConfigs
    // differently from the fp GEMV, which is why the two keep separate caches.
    const int lut = matmulNbitsLutGemvConfig(matmul_lut::Phase::DecodeDp4a, 1,
                                    static_cast<int>(N), static_cast<int>(K),
                                    static_cast<int>(bs), zp != nullptr);
    if (lut >= 0) {
        dp4a_cache[key] = lut;
        return lut;
    }

    int best = tuneDp4aConfig<ZpT>(stream, a_qb, a_scale, B, sc, zp, bi, out,
                                   N, K, bs);
    dp4a_cache[key] = best;
    return best;
}

/* -----------------------------------------------------------------------
 * W4A8 dp4a GEMV-M: the same integer-dot GEMV with rows blocked.
 *
 * Why this and not the fp M-blocked path for the verify pass: at M > 1 the fp
 * kernel is already read-once, and Phase H established that it is nonetheless
 * ~2.5x less efficient per byte than the single-row path -- because the nibble
 * unpack sits inside the row loop, so a tile_m=4 block dequantizes every weight
 * four times, and hoisting it costs more live state than it saves. The integer
 * form does not have that trade to make: the unpack is two mask instructions
 * per uint32 and they are already outside the row loop, so a fourth row costs
 * two sudot4 and nothing else.
 *
 * The config table mirrors kGemvMConfigs so the tile shapes are ones already
 * known not to spill, minus the 1024-thread row (K/32 <= 384 here).
 * ----------------------------------------------------------------------- */

static constexpr GemvMConfig kGemvMDp4aConfigs[] = {
    {  64,  8, 1}, {  64, 16, 1}, {  64,  2, 2}, {  64,  4, 2},
    {  64,  4, 4}, {  64,  8, 4}, {  64,  2, 8}, {  64,  4, 8},
    { 128,  8, 1}, { 128, 16, 1}, { 128,  2, 2}, { 128,  4, 2},
    { 128,  4, 4}, { 128,  8, 4}, { 128,  2, 8}, { 128,  4, 8},
    { 256,  8, 1}, { 256, 16, 1}, { 256,  2, 2}, { 256,  4, 2},
    { 256,  4, 4}, { 256,  8, 4}, { 256,  2, 8}, { 256,  4, 8},
    { 512,  8, 1}, { 512, 16, 1}, { 512,  2, 2}, { 512,  4, 2},
    { 512,  4, 4}, { 512,  8, 4}, { 512,  2, 8}, { 512,  4, 8},
    {  64, 16, 4}, { 128, 16, 4}, { 256, 16, 4}, { 512, 16, 4},
    {  64,  8, 8}, { 128,  8, 8}, { 256,  8, 8}, { 512,  8, 8},
    {  64,  2, 6}, {  64,  4, 6}, { 128,  2, 6}, { 128,  4, 6},
    { 256,  2, 6}, { 256,  4, 6},
    {  64,  2, 3}, {  64,  4, 3}, { 128,  2, 3}, { 128,  4, 3},
    { 256,  2, 3}, { 256,  4, 3},
};
static constexpr int kNumGemvMDp4aConfigs =
    static_cast<int>(sizeof(kGemvMDp4aConfigs) / sizeof(kGemvMDp4aConfigs[0]));

template <typename ZpT = uint8_t>
static void launchDp4aMConfig(
    int config_id, hipStream_t stream,
    const int8_t* a_qb, const float* a_scale,
    const uint8_t* B, const __half* sc, const ZpT* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K, int64_t bs)
{
    auto& c = kGemvMDp4aConfigs[config_id];
    dim3 grid(static_cast<unsigned>((N + c.tile_n - 1) / c.tile_n),
              static_cast<unsigned>((M + c.tile_m - 1) / c.tile_m), 1u);
    dim3 block(c.threads);

    // The (BS, TN, TM) at every case ID below MUST match
    // kGemvMDp4aConfigs[ID]; see launchGemvConfigI8 for what drift costs.
#define DP4A_M_CASE(ID, BS, TN, TM)                                            \
    case ID:                                                                   \
        hipLaunchKernelGGL(                                                    \
            HIP_KERNEL_NAME(matmul_nbits_gemv_dp4a_kernel<BS, TN, TM, ZpT>),   \
            grid, block, 0, stream, a_qb, a_scale, B, sc, zp, bi, out,         \
            M, N, K, bs);                                                      \
        break

#define DP4A_M_BLOCK(BASE, BS)                                                 \
    DP4A_M_CASE(BASE + 0, BS,  8, 1); DP4A_M_CASE(BASE + 1, BS, 16, 1);        \
    DP4A_M_CASE(BASE + 2, BS,  2, 2); DP4A_M_CASE(BASE + 3, BS,  4, 2);        \
    DP4A_M_CASE(BASE + 4, BS,  4, 4); DP4A_M_CASE(BASE + 5, BS,  8, 4);        \
    DP4A_M_CASE(BASE + 6, BS,  2, 8); DP4A_M_CASE(BASE + 7, BS,  4, 8)

    switch (config_id) {
        DP4A_M_BLOCK( 0,   64);
        DP4A_M_BLOCK( 8,  128);
        DP4A_M_BLOCK(16,  256);
        DP4A_M_BLOCK(24,  512);
        DP4A_M_CASE(32,   64, 16, 4); DP4A_M_CASE(33,  128, 16, 4);
        DP4A_M_CASE(34,  256, 16, 4); DP4A_M_CASE(35,  512, 16, 4);
        DP4A_M_CASE(36,   64,  8, 8); DP4A_M_CASE(37,  128,  8, 8);
        DP4A_M_CASE(38,  256,  8, 8); DP4A_M_CASE(39,  512,  8, 8);
        DP4A_M_CASE(40,   64,  2, 6); DP4A_M_CASE(41,   64,  4, 6);
        DP4A_M_CASE(42,  128,  2, 6); DP4A_M_CASE(43,  128,  4, 6);
        DP4A_M_CASE(44,  256,  2, 6); DP4A_M_CASE(45,  256,  4, 6);
        DP4A_M_CASE(46,   64,  2, 3); DP4A_M_CASE(47,   64,  4, 3);
        DP4A_M_CASE(48,  128,  2, 3); DP4A_M_CASE(49,  128,  4, 3);
        DP4A_M_CASE(50,  256,  2, 3); DP4A_M_CASE(51,  256,  4, 3);
        default: break;
    }
#undef DP4A_M_BLOCK
#undef DP4A_M_CASE
}

static std::unordered_map<std::string, int> dp4a_m_cache;
static std::mutex dp4a_m_tune_mutex;

template <typename ZpT = uint8_t>
static int tuneDp4aMConfig(
    hipStream_t stream,
    const int8_t* a_qb, const float* a_scale,
    const uint8_t* B, const __half* sc, const ZpT* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K, int64_t bs)
{
    const GemvMCandidates cand =
        gemvMCandidates(kGemvMDp4aConfigs, kNumGemvMDp4aConfigs, M, N);
    // 512 threads, tile_n 8, tile_m 4: read-once default.
    int best_id = cand.heuristic >= 0 ? cand.heuristic : 29;
    if (cand.count == 0) return best_id;

    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0);
    hipEventCreate(&ev1);

    constexpr int WARMUP = 3;
    constexpr int ITERS  = 5;
    constexpr int kFloorIters = 15;  // extra iters for sub-0.1ms configs

    settleClock(ev0, ev1, stream, [&]{
        launchDp4aMConfig<ZpT>(cand.ids[0], stream, a_qb, a_scale, B, sc, zp,
                               bi, out, M, N, K, bs);
    });

    float best_ms = 1e30f;
    for (int i = 0; i < cand.count; i++) {
        const int cid = cand.ids[i];
        // nullptr evict: one traffic class, see gemvMCandidates.
        float cfg_best_ms = timeConfigPeak(ev0, ev1, stream, WARMUP, ITERS,
                                           kFloorIters, 0.1f, nullptr, [&]{
            launchDp4aMConfig<ZpT>(cid, stream, a_qb, a_scale, B, sc, zp, bi,
                                   out, M, N, K, bs);
        });

        CUSTOM_KERNELS_DEBUG_LOG(
            "[custom_kernels]   dp4a configM[%2d] threads=%3d tile_n=%d "
            "tile_m=%d : %.4f ms\n",
            cid, kGemvMDp4aConfigs[cid].threads, kGemvMDp4aConfigs[cid].tile_n,
            kGemvMDp4aConfigs[cid].tile_m, cfg_best_ms);

        if (cfg_best_ms < best_ms) { best_ms = cfg_best_ms; best_id = cid; }
    }
    hipEventDestroy(ev0);
    hipEventDestroy(ev1);

    CUSTOM_KERNELS_DEBUG_LOG(
        "[custom_kernels] dp4a-M autotune: M=%lld N=%lld K=%lld bs=%lld -> "
        "best configM[%d] threads=%d tile_n=%d tile_m=%d (%.4f ms/iter, "
        "heuristic was configM[%d])\n",
        (long long)M, (long long)N, (long long)K, (long long)bs, best_id,
        kGemvMDp4aConfigs[best_id].threads, kGemvMDp4aConfigs[best_id].tile_n,
        kGemvMDp4aConfigs[best_id].tile_m, best_ms, cand.heuristic);

    return best_id;
}

// Block size of the K-parallel dp4a kernels at M > 1 in lookup mode. The
// shared heuristic takes 64 threads for every K, which leaves a thread two
// 32-wide K chunks at K = 4096 and four at K = 8192. At 2..4 rows (the tiles
// of 2 and 4 rows) a thread per chunk, up to 256, is the faster launch; the
// tile of 8 rows keeps 64, where wider blocks lose on wide outputs. Per call
// (us, gfx1151, cold weights), 64 threads -> a thread per chunk; the last
// column is what 5 rows would cost and is not taken:
//   K -> N             2 rows           4 rows           5 rows
//   4096 -> 2048       44.8 -> 32.0     47.6 -> 36.4     42.3 -> 41.5
//   4096 -> 4096       68.6 -> 54.9     87.7 -> 60.8     67.9 -> 70.5
//   4096 -> 12288     164.1 -> 147.2   186.6 -> 155.0   170.2 -> 198.4
//   4096 -> 151936     1598 -> 1612     1676 -> 1621     1773 -> 2209
//   6144 -> 2560       56.3 -> 53.5     63.3 -> 61.6     58.2 -> 67.9
//   8192 -> 256        18.8 -> 12.8     21.5 -> 15.9     20.4 -> 18.1
//   10240 -> 324       15.9 -> 16.1     18.3 -> 18.2     18.4 -> 21.8
//   11008 -> 4096     141.4 -> 134.3   149.6 -> 142.1   147.7 -> 159.9
// HIPDNN_EP_MATMUL_DP4A_M_THREADS=64|128|256 takes that block size for every
// K and row count (64 is the rule before this one, the A/B control).
static int dp4aRowThreads(int64_t M, int64_t K) {
    static const int forced = dp4aEnvInt("HIPDNN_EP_MATMUL_DP4A_M_THREADS", 0);
    if (forced == 64 || forced == 128 || forced == 256) return forced;
    // The 6-row tile takes the same rule (dense matmuls of a 5-row verify call
    // of a hidden-2048 MoE model: 11.38 ms at 64 threads -> 10.68 ms); the
    // 8-row tile keeps 64. HIPDNN_EP_MATMUL_DP4A_M_THREADS_MAX_M=4 is the A/B
    // control.
    static const int max_m = dp4aEnvInt("HIPDNN_EP_MATMUL_DP4A_M_THREADS_MAX_M", 6);
    if (M > max_m) return 64;
    const int64_t chunks = K / 32;
    return chunks >= 256 ? 256 : (chunks >= 128 ? 128 : 64);
}

template <typename ZpT = uint8_t>
static int getOrTuneDp4aMConfig(
    hipStream_t stream,
    const int8_t* a_qb, const float* a_scale,
    const uint8_t* B, const __half* sc, const ZpT* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K, int64_t bs)
{
    // HIPDNN_EP_MATMUL_DP4A_M_CFG=<id> pins the M>1 dp4a config (an index into
    // kGemvMDp4aConfigs) for every shape, so a candidate can be measured.
    {
        static const int forced = dp4aEnvInt("HIPDNN_EP_MATMUL_DP4A_M_CFG", -1);
        if (forced >= 0 && forced < kNumGemvMDp4aConfigs) return forced;
    }
    // Lookup mode answers from the heuristic and never sweeps; see
    // getOrTuneGemvMConfig for why this table cannot come from the offline LUT.
    if (matmulNbitsLutLookupEnabled()) {
        const GemvMCandidates cand =
            gemvMCandidates(kGemvMDp4aConfigs, kNumGemvMDp4aConfigs, M, N);
        // No candidate means N = 1 (every tile is wider than the output). The
        // narrowest read-once tile, with its second column bounds-checked away,
        // rather than the 512-thread tile_m = 4 default, which reads the weight
        // twice at 5..8 rows.
        int cid = cand.heuristic >= 0 ? cand.heuristic
                                      : (M <= 2 ? 2 : M <= 4 ? 4 : 6);
        // HIPDNN_EP_MATMUL_DP4A_TILE3=0: 3 rows in the 4-row tile, the A/B
        // control of the 3-row tile (also in launchDp4aGroupRowsTile).
        static const bool tile3 = dp4aEnvInt("HIPDNN_EP_MATMUL_DP4A_TILE3", 1) != 0;
        if (!tile3 && (cid == 46 || cid == 47)) cid = 4;
        // The shared heuristic keeps tile_n = 2 under tile_m = 8 because
        // partial[8][4] spills in the fp kernel. The integer-dot kernel holds
        // it, and for wide outputs at 5..8 rows {64, 4, 8} is the faster of the
        // two (us per call at M = 5 / 7 / 8, pinned with the knob above):
        //   N = 16384   182 / 178 / 178  ->  175 / 174 / 176
        //   N = 65536   759 / 743 / 727  ->  716 / 719 / 737
        //   N = 248320 2521 / 2388 / 2335 -> 2364 / 2346 / 2274
        // At N = 7168 it loses (89 / 89 / 91 -> 104 / 111 / 96), as at every
        // narrower shape measured, hence the threshold.
        if (cid == 6 && N >= 15360) cid = 7;
        if (cid == 40 && N >= 15360) cid = 41;
        // The heuristic's tiles are the 64-thread ones (ids 2..7, 40..41); the
        // same tile at 128 and 256 threads is 8 and 16 entries on (2 and 4 for
        // the 6-row tiles).
        if (cid < 8) {
            const int threads = dp4aRowThreads(M, K);
            cid += threads == 256 ? 16 : (threads == 128 ? 8 : 0);
        } else if (cid == 40 || cid == 41 || cid == 46 || cid == 47) {
            const int threads = dp4aRowThreads(M, K);
            cid += threads == 256 ? 4 : (threads == 128 ? 2 : 0);
        }
        return cid;
    }

    std::string key = std::to_string(M) + "_" + std::to_string(N) + "_" +
                      std::to_string(K) + "_" + std::to_string(bs) + "_" +
                      (zp ? (sizeof(ZpT) == 2 ? "2" : "1") : "0");

    std::lock_guard<std::mutex> lock(dp4a_m_tune_mutex);
    auto it = dp4a_m_cache.find(key);
    if (it != dp4a_m_cache.end())
        return it->second;

    int best = tuneDp4aMConfig<ZpT>(stream, a_qb, a_scale, B, sc, zp, bi, out,
                                    M, N, K, bs);
    dp4a_m_cache[key] = best;
    return best;
}

/* -----------------------------------------------------------------------
 * W4A8 dp4a small-K GEMV: one thread per output column, every row.
 *
 * The dp4a kernels above split K across a block's threads (thread t takes the
 * 32-element chunks t, t + BLOCK_SIZE, ...) and then reduce tile_m * tile_n
 * partials across lanes. At K = 320 -- Flash-Next's hyper-connection
 * input_mix_weight_up, 97 calls per forward on a 1.6 MB weight -- there are 10
 * chunks, so 54 of 64 threads hold no K work and the cross-lane reduction,
 * which grows with tile_m, is most of the kernel: 1.95 ms per forward at M=1
 * against 7.09 ms at M=8.
 *
 * Here a thread owns one column and walks all of K itself, so there is no
 * reduction, and a row costs eight sudot4 per 32 weights against activations
 * read from LDS (every lane of a wave reads the same address). It consumes the
 * same per-group int8 activations and applies the same per-chunk scale as the
 * kernels above; only the float summation order over chunks differs.
 * ----------------------------------------------------------------------- */
static constexpr int kDp4aSmallKMaxK    = 1024;  // LDS bound; the dispatch rule is dp4aUseSmallK()
static constexpr int kDp4aSmallKMaxM    = 8;
static constexpr int kDp4aSmallKThreads = 64;

// Tuning knobs, for A/B runs:
//   HIPDNN_EP_MATMUL_DP4A_SMALLK_MAXK  largest K the column-per-thread kernel takes (default 640)
//   HIPDNN_EP_MATMUL_DP4A_SMALLK_MINM  fewest rows it takes (default 2)
//   HIPDNN_EP_MATMUL_DP4A_QUANT_G      0: the block-per-group activation quantizer
static int dp4aSmallKLimitK() {
    static const int v = [] {
        const int k = dp4aEnvInt("HIPDNN_EP_MATMUL_DP4A_SMALLK_MAXK", 640);
        return k < 32 ? 32 : (k > kDp4aSmallKMaxK ? kDp4aSmallKMaxK : k);
    }();
    return v;
}
static int dp4aSmallKMinM() {
    static const int v = [] {
        const int m = dp4aEnvInt("HIPDNN_EP_MATMUL_DP4A_SMALLK_MINM", 2);
        return m < 1 ? 1 : m;
    }();
    return v;
}
static bool dp4aQuantPerGroup() {
    static const bool v = dp4aEnvInt("HIPDNN_EP_MATMUL_DP4A_QUANT_G", 1) != 0;
    return v;
}

// Activation quantizer for block_size == 32, one thread per (row, K-group): the
// same per-group scale, rounding and deinterleaved byte layout as
// matmul_nbits_quant_act_i8_kernel (bit-identical output), without its block of
// 128 threads, two barriers and cross-wave max reduction per 32 values. Every
// dp4a matmul starts with this launch, and with M rows of K = 10240 the block
// form is M * 320 blocks to quantize M * 10240 values: per call 24.2 -> 18.3 us
// at M=7 on 324x10240 (96 calls per Flash-Next forward), 15.5 -> 14.3 on
// 640x2560 (108 calls), 9.4 -> 8.0 on 96x2560; M=1 gains 0-7%.
__global__ void matmul_nbits_quant_act_i8_g32_kernel(
    const __half* __restrict__ A_all,
    int8_t*       __restrict__ a_qb_all,
    float*        __restrict__ a_scale_all,
    int M, int K, int k_blocks)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * k_blocks) return;
    const int row = idx / k_blocks;
    const int grp = idx - row * k_blocks;
    const __half* __restrict__ A =
        A_all + static_cast<int64_t>(row) * K + grp * 32;

    float v[32];
    float gmax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; j++) {
        v[j] = static_cast<float>(A[j]);
        gmax = fmaxf(gmax, fabsf(v[j]));
    }
    const float scale     = (gmax > 0.0f) ? (gmax * (1.0f / 127.0f)) : 1.0f;
    const float inv_scale = (gmax > 0.0f) ? (127.0f / gmax) : 0.0f;
    a_scale_all[static_cast<int64_t>(row) * k_blocks + grp] = scale;

    int* __restrict__ q = reinterpret_cast<int*>(
        a_qb_all + static_cast<int64_t>(row) * K + grp * 32);
#pragma unroll
    for (int c = 0; c < 4; c++) {
        unsigned lo = 0, hi = 0;
#pragma unroll
        for (int h = 0; h < 4; h++) {
            int e = __float2int_rn(v[c * 8 + 2 * h] * inv_scale);
            int o = __float2int_rn(v[c * 8 + 2 * h + 1] * inv_scale);
            e = max(-127, min(127, e));
            o = max(-127, min(127, o));
            lo |= (static_cast<unsigned>(e) & 0xFFu) << (8 * h);
            hi |= (static_cast<unsigned>(o) & 0xFFu) << (8 * h);
        }
        q[c * 2]     = static_cast<int>(lo);
        q[c * 2 + 1] = static_cast<int>(hi);
    }
}

// Default ON; HIPDNN_EP_MATMUL_DP4A_SMALLK=0 restores the K-parallel kernels.
static bool dp4aSmallKEnabled() {
    static const bool enabled = [] {
#ifdef _WIN32
        char buf[8];
        unsigned long n = GetEnvironmentVariableA(
            "HIPDNN_EP_MATMUL_DP4A_SMALLK", buf, sizeof(buf));
        return !(n > 0 && buf[0] == '0');
#else
        const char* v = getenv("HIPDNN_EP_MATMUL_DP4A_SMALLK");
        return !(v && v[0] == '0');
#endif
    }();
    return enabled;
}

// Measured per call on gfx1151 (us, K-parallel -> column-per-thread):
//   K = 320, N = 10240: wins from 2 rows on (the comment above).
//   K = 640, N = 2560:  12.1 -> 13.9 at M=2, 15.7 -> 16.4 at M=4, but 22.6 -> 17.4 at M=5 and 23.1 -> 20.1 at
//                       M=7: only once the K-parallel path has to take its tile_m=8 kernels.
//   M = 1 loses at both (9.7 -> 12.3, 14.5 -> 18.3), so one row never comes here.
static bool dp4aUseSmallK(int64_t M, int64_t K) {
    if (!dp4aSmallKEnabled() || M > kDp4aSmallKMaxM || K > dp4aSmallKLimitK())
        return false;
    if (M < 2 || M < dp4aSmallKMinM()) return false;
    return K <= 512 || M >= 5;
}
template <typename ZpT = uint8_t>
__global__ __launch_bounds__(kDp4aSmallKThreads)
void matmul_nbits_gemv_dp4a_smallk_kernel(
    const int8_t*  __restrict__ a_qb,
    const float*   __restrict__ a_scale,
    const uint8_t* __restrict__ B,
    const __half*  __restrict__ scales,
    const ZpT*     __restrict__ zp,
    const __half*  __restrict__ bias,
    __half*        __restrict__ output,
    int M, int N, int K, int block_size)
{
    constexpr int kMaxChunks = kDp4aSmallKMaxK / 32;
    __shared__ int   s_a[kDp4aSmallKMaxM * kDp4aSmallKMaxK / 4];
    __shared__ int   s_sum[kDp4aSmallKMaxM * kMaxChunks];
    __shared__ float s_sc[kDp4aSmallKMaxM * kMaxChunks];

    const int tid      = threadIdx.x;
    const int chunks   = K / 32;
    const int k_blocks = (K + block_size - 1) / block_size;
    const int bs_shift = __builtin_ctz(static_cast<unsigned>(block_size));

    // Row r, chunk c of the deinterleaved int8 activations is the 8 ints at
    // (r * chunks + c) * 8, the same offset in s_a as in a_qb.
    const int* a_words = reinterpret_cast<const int*>(a_qb);
    for (int i = tid; i < M * (K / 4); i += kDp4aSmallKThreads)
        s_a[i] = a_words[i];
    for (int i = tid; i < M * chunks; i += kDp4aSmallKThreads) {
        const int r = i / chunks;
        const int c = i - r * chunks;
        s_sc[i] = a_scale[r * k_blocks + ((c * 32) >> bs_shift)];
    }
    __syncthreads();
    for (int i = tid; i < M * chunks; i += kDp4aSmallKThreads) {
        int s = 0;
#pragma unroll
        for (int j = 0; j < 8; j++)
            s = hipdnn_sudot4(s_a[i * 8 + j], 0x01010101, s);
        s_sum[i] = s;
    }
    __syncthreads();

    const int n = blockIdx.x * kDp4aSmallKThreads + tid;
    if (n >= N) return;
    const uint8_t* b_col = B + static_cast<int64_t>(n) * (K / 2);
    const __half*  s_col = scales + static_cast<int64_t>(n) * k_blocks;
    const ZpT*     z_col = zp ? zp + static_cast<int64_t>(n) * k_blocks : nullptr;

    float acc[kDp4aSmallKMaxM];
#pragma unroll
    for (int r = 0; r < kDp4aSmallKMaxM; r++)
        acc[r] = 0.0f;

    for (int c = 0; c < chunks; c++) {
        const uint4 b = *reinterpret_cast<const uint4*>(b_col + c * 16);
        const unsigned comp[4] = {b.x, b.y, b.z, b.w};
        int lo_w[4], hi_w[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            lo_w[j] = static_cast<int>(comp[j] & 0x0F0F0F0Fu);
            hi_w[j] = static_cast<int>((comp[j] >> 4) & 0x0F0F0F0Fu);
        }
        const int   grp = (c * 32) >> bs_shift;
        const float sv  = static_cast<float>(s_col[grp]);
        // M is uniform, so the predicate keeps the unroll static.
#pragma unroll
        for (int r = 0; r < kDp4aSmallKMaxM; r++) {
            if (r >= M) continue;
            const int* a = s_a + (r * chunks + c) * 8;
            int dot = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                dot = hipdnn_sudot4(a[2 * j], lo_w[j], dot);
                dot = hipdnn_sudot4(a[2 * j + 1], hi_w[j], dot);
            }
            if constexpr (sizeof(ZpT) == 2) {
                const float zv = z_col ? static_cast<float>(z_col[grp]) : 8.0f;
                acc[r] += s_sc[r * chunks + c] * sv *
                          (static_cast<float>(dot) -
                           static_cast<float>(s_sum[r * chunks + c]) * zv);
            } else {
                const int zv = z_col ? static_cast<int>(z_col[grp]) : 8;
                acc[r] += s_sc[r * chunks + c] * sv *
                          static_cast<float>(dot - s_sum[r * chunks + c] * zv);
            }
        }
    }

    const float bv = bias ? static_cast<float>(bias[n]) : 0.0f;
#pragma unroll
    for (int r = 0; r < kDp4aSmallKMaxM; r++) {
        if (r >= M) continue;
        output[static_cast<int64_t>(r) * N + n] = static_cast<__half>(acc[r] + bv);
    }
}

/* -----------------------------------------------------------------------
 * Single-row fp16 GEMV for short K (decode, M == 1).
 *
 * At K <= 512 a column holds at most 16 chunks of 32 weights, too few for the
 * K-parallel dp4a kernels to give a block's threads work, and those kernels
 * also need an activation-quantization launch first. The column-per-thread
 * kernel above loses at one row because its lanes read 16-byte pieces of
 * different columns, K/2 bytes apart. Here thread t of a block takes chunk
 * t % ch of column t / ch (ch = K / 32): a column's packed weights are K/2
 * contiguous bytes, so a block's weights are one contiguous, fully coalesced
 * read, as are its scales at block_size 32. The fp16 activation row is staged
 * in LDS, and a column's ch partial sums meet in LDS.
 * ----------------------------------------------------------------------- */
static constexpr int kM1SmallKMaxK = 512;
static constexpr int kM1SmallKCols = 16;

// Default ON; HIPDNN_EP_MATMUL_M1_SMALLK=0 restores the dp4a / fp GEMV paths.
static bool m1SmallKEnabled() {
    static const bool enabled = [] {
#ifdef _WIN32
        char buf[8];
        unsigned long n = GetEnvironmentVariableA(
            "HIPDNN_EP_MATMUL_M1_SMALLK", buf, sizeof(buf));
        return !(n > 0 && buf[0] == '0');
#else
        const char* v = getenv("HIPDNN_EP_MATMUL_M1_SMALLK");
        return !(v && v[0] == '0');
#endif
    }();
    return enabled;
}

template <bool kHeads>
__device__ __forceinline__ void m1SmallKBody(
    const __half*  __restrict__ A,
    const uint8_t* __restrict__ B,
    const __half*  __restrict__ scales,
    const uint8_t* __restrict__ zp,
    const __half*  __restrict__ bias,
    __half*        __restrict__ output,
    int N, int K, int bs_shift, unsigned blocks_per_a, int64_t lda)
{
    __shared__ __align__(16) __half s_a[kM1SmallKMaxK];
    __shared__ float s_part[kM1SmallKCols * (kM1SmallKMaxK / 32)];

    const int ch       = K >> 5;
    const int threads  = kM1SmallKCols * ch;
    const int tid      = threadIdx.x;
    const int k_blocks = (K + (1 << bs_shift) - 1) >> bs_shift;
    // Every blocks_per_a blocks read their own activation row. The
    // single-row kernel must not pay for the division.
    if constexpr (kHeads)
        A += static_cast<int64_t>(blockIdx.x / blocks_per_a) * lda;
    for (int i = tid; i < K; i += threads)
        s_a[i] = A[i];

    const int col = tid / ch;
    const int c   = tid - col * ch;
    const int n   = blockIdx.x * kM1SmallKCols + col;
    uint4 b = make_uint4(0u, 0u, 0u, 0u);
    float sv = 0.0f, zv = 8.0f;
    if (n < N) {
        b = reinterpret_cast<const uint4*>(B)[
            static_cast<int64_t>(blockIdx.x) * threads + tid];
        const int64_t g = static_cast<int64_t>(n) * k_blocks + ((c * 32) >> bs_shift);
        sv = static_cast<float>(scales[g]);
        if (zp) zv = static_cast<float>(zp[g]);
    }
    __syncthreads();

    // Byte j of the chunk holds weights 2j (low nibble) and 2j + 1 (high).
    const unsigned w[4] = {b.x, b.y, b.z, b.w};
    const __half2* a2 = reinterpret_cast<const __half2*>(s_a + c * 32);
    float acc = 0.0f, asum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; j++) {
#pragma unroll
        for (int h = 0; h < 4; h++) {
            const unsigned byte = (w[j] >> (8 * h)) & 0xFFu;
            const float2 av = __half22float2(a2[j * 4 + h]);
            acc  += av.x * static_cast<float>(byte & 0xFu) +
                    av.y * static_cast<float>(byte >> 4);
            asum += av.x + av.y;
        }
    }
    s_part[tid] = (n < N) ? sv * (acc - zv * asum) : 0.0f;
    __syncthreads();

    if (tid < kM1SmallKCols) {
        const int nn = blockIdx.x * kM1SmallKCols + tid;
        if (nn < N) {
            float s = bias ? static_cast<float>(bias[nn]) : 0.0f;
            for (int j = 0; j < ch; j++)
                s += s_part[tid * ch + j];
            output[nn] = static_cast<__half>(s);
        }
    }
}

__global__ __launch_bounds__(kM1SmallKCols * (kM1SmallKMaxK / 32))
void matmul_nbits_gemv_m1_smallk_kernel(
    const __half*  __restrict__ A,
    const uint8_t* __restrict__ B,
    const __half*  __restrict__ scales,
    const uint8_t* __restrict__ zp,
    const __half*  __restrict__ bias,
    __half*        __restrict__ output,
    int N, int K, int bs_shift)
{
    m1SmallKBody<false>(A, B, scales, zp, bias, output, N, K, bs_shift, 1u, 0);
}

__global__ __launch_bounds__(kM1SmallKCols * (kM1SmallKMaxK / 32))
void matmul_nbits_gemv_m1_smallk_heads_kernel(
    const __half*  __restrict__ A,
    const uint8_t* __restrict__ B,
    const __half*  __restrict__ scales,
    const uint8_t* __restrict__ zp,
    __half*        __restrict__ output,
    int N, int K, int bs_shift, unsigned blocks_per_a, int64_t lda)
{
    m1SmallKBody<true>(A, B, scales, zp, nullptr, output, N, K, bs_shift,
                       blocks_per_a, lda);
}

static int launchM1SmallK(void* stream_v, const void* A, const void* B,
                          const void* scales, const void* zp_u8,
                          const void* bias, void* out, int64_t N, int64_t K,
                          int64_t block_size, int64_t rows_per_a, int64_t lda)
{
    // A column's weights are read as K / 2 contiguous bytes, which is the
    // packed row only when block_size divides K.
    if (K < 32 || K % 32 != 0 || K > kM1SmallKMaxK || N < 1 ||
        block_size < 32 || (block_size & (block_size - 1)) ||
        K % block_size != 0)
        return hipErrorInvalidValue;
    const int ch = static_cast<int>(K / 32);
    const dim3 grid(static_cast<unsigned>((N + kM1SmallKCols - 1) / kM1SmallKCols));
    const dim3 block(static_cast<unsigned>(kM1SmallKCols * ch));
    const int bs_shift = __builtin_ctzll(static_cast<unsigned long long>(block_size));
    (void)hipGetLastError();
    if (rows_per_a == N) {
        hipLaunchKernelGGL(matmul_nbits_gemv_m1_smallk_kernel, grid, block, 0,
                           static_cast<hipStream_t>(stream_v),
                           static_cast<const __half*>(A),
                           static_cast<const uint8_t*>(B),
                           static_cast<const __half*>(scales),
                           static_cast<const uint8_t*>(zp_u8),
                           static_cast<const __half*>(bias),
                           static_cast<__half*>(out),
                           static_cast<int>(N), static_cast<int>(K), bs_shift);
    } else {
        hipLaunchKernelGGL(matmul_nbits_gemv_m1_smallk_heads_kernel, grid, block, 0,
                           static_cast<hipStream_t>(stream_v),
                           static_cast<const __half*>(A),
                           static_cast<const uint8_t*>(B),
                           static_cast<const __half*>(scales),
                           static_cast<const uint8_t*>(zp_u8),
                           static_cast<__half*>(out),
                           static_cast<int>(N), static_cast<int>(K), bs_shift,
                           static_cast<unsigned>(rows_per_a / kM1SmallKCols), lda);
    }
    return hipGetLastError();
}

extern "C" int hip_matmul_nbits_m1_smallk(
    void* stream_v,
    const void* A, const void* B, const void* scales, const void* zp_u8,
    const void* bias, void* out,
    int64_t N, int64_t K, int64_t block_size)
{
    if (!m1SmallKEnabled()) return hipErrorNotSupported;
    return launchM1SmallK(stream_v, A, B, scales, zp_u8, bias, out, N, K,
                          block_size, N, 0);
}

extern "C" int hip_matmul_nbits_m1_smallk_heads(
    void* stream_v,
    const void* A, int64_t lda, const void* B, const void* scales,
    const void* zp_u8, void* out,
    int64_t heads, int64_t n, int64_t K, int64_t block_size)
{
    if (heads < 1 || n < 1 || n % kM1SmallKCols != 0 || lda < K)
        return hipErrorInvalidValue;
    return launchM1SmallK(stream_v, A, B, scales, zp_u8, nullptr, out,
                          heads * n, K, block_size, n, lda);
}

/* -------------------------------------------------------------------------
 * Per-head int4 GEMV over the rows of a MatMulNBits weight (MLA query absorb).
 *
 * W is [heads * rows, K] int4 with its blocks along K, and head h computes
 * out_h[k] = sum over j < rows of x_h[j] * W[h * rows + j, k], i.e. x_h times
 * the head's rows: the reduction runs across the quantization blocks, not
 * along them. Thread (c, r) of a block owns the 8 consecutive k of one packed
 * uint32 in column group c of the block's 256-wide tile and walks rows
 * r, r + kAbsorbRowLanes, ...: a wave's 32 lanes read 128 contiguous bytes
 * of one row, and a row's block scale and zero point are shared by a lane's
 * 8 weights, so each row costs one fused multiply-add per weight plus one
 * for the zero point. The row lanes' partial sums meet in LDS.
 * ----------------------------------------------------------------------- */
static constexpr int kAbsorbCols = 32;     // threads along K per row lane
static constexpr int kAbsorbRowLanes = 8;  // rows in flight per block
static constexpr int kAbsorbTile = kAbsorbCols * 8;
static constexpr int kAbsorbMaxRows = 512;

__global__ __launch_bounds__(kAbsorbCols * kAbsorbRowLanes)
void mla_absorb_q_int4_kernel(
    const __half*  __restrict__ x,
    const uint8_t* __restrict__ W,
    const __half*  __restrict__ scales,
    const uint8_t* __restrict__ zp,
    __half*        __restrict__ out,
    int rows, int K, int R, int bs_shift, int64_t ldx, int64_t ldo)
{
    __shared__ float s_x[kAbsorbMaxRows];
    __shared__ float s_part[kAbsorbRowLanes][kAbsorbTile];

    const int h   = blockIdx.x;
    const int tid = threadIdx.x;
    const int c   = tid % kAbsorbCols;
    const int r   = tid / kAbsorbCols;
    const int k0  = blockIdx.y * kAbsorbTile + c * 8;
    const __half* xh = x + h * ldx;
    __half* oh = out + h * ldo;
    for (int i = tid; i < rows; i += kAbsorbCols * kAbsorbRowLanes)
        s_x[i] = static_cast<float>(xh[i]);
    // The rotary part of the query passes through after the K latent dims.
    if (blockIdx.y == 0)
        for (int i = tid; i < R; i += kAbsorbCols * kAbsorbRowLanes)
            oh[K + i] = xh[rows + i];
    __syncthreads();

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float zacc = 0.f;
    if (k0 < K) {
        const int k_blocks = K >> bs_shift;
        const int g = k0 >> bs_shift;
        const int64_t row0 = static_cast<int64_t>(h) * rows;
#pragma unroll 4
        for (int j = r; j < rows; j += kAbsorbRowLanes) {
            const int64_t row = row0 + j;
            const uint32_t w = *reinterpret_cast<const uint32_t*>(
                W + row * (K >> 1) + (k0 >> 1));
            const float a = s_x[j] * static_cast<float>(scales[row * k_blocks + g]);
            zacc += a * (zp ? static_cast<float>(zp[row * k_blocks + g]) : 8.0f);
#pragma unroll
            for (int i = 0; i < 8; i++)
                acc[i] += a * static_cast<float>((w >> (4 * i)) & 0xFu);
        }
    }
#pragma unroll
    for (int i = 0; i < 8; i++)
        s_part[r][c * 8 + i] = acc[i] - zacc;
    __syncthreads();

    const int k = blockIdx.y * kAbsorbTile + tid;
    if (tid < kAbsorbTile && k < K) {
        float s = 0.f;
#pragma unroll
        for (int i = 0; i < kAbsorbRowLanes; i++)
            s += s_part[i][tid];
        oh[k] = static_cast<__half>(s);
    }
}

extern "C" int hip_mla_absorb_q_int4(
    void* stream_v,
    const void* x, int64_t ldx, const void* W, const void* scales,
    const void* zp_u8, void* out, int64_t ldo,
    int64_t heads, int64_t rows, int64_t K, int64_t R, int64_t block_size)
{
    if (heads < 1 || rows < 1 || rows > kAbsorbMaxRows || K < 32 ||
        K % 32 != 0 || R < 0 || ldx < rows + R || ldo < K + R ||
        block_size < 32 || (block_size & (block_size - 1)) ||
        K % block_size != 0)
        return hipErrorInvalidValue;
    (void)hipGetLastError();
    hipLaunchKernelGGL(mla_absorb_q_int4_kernel,
                       dim3(static_cast<unsigned>(heads),
                            static_cast<unsigned>((K + kAbsorbTile - 1) / kAbsorbTile)),
                       dim3(kAbsorbCols * kAbsorbRowLanes), 0,
                       static_cast<hipStream_t>(stream_v),
                       static_cast<const __half*>(x),
                       static_cast<const uint8_t*>(W),
                       static_cast<const __half*>(scales),
                       static_cast<const uint8_t*>(zp_u8),
                       static_cast<__half*>(out),
                       static_cast<int>(rows), static_cast<int>(K),
                       static_cast<int>(R),
                       __builtin_ctzll(static_cast<unsigned long long>(block_size)),
                       ldx, ldo);
    return hipGetLastError();
}

// Per-group int8 quantization of M activation rows, the first launch of every
// dp4a matmul: one thread per (row, K-group) for block_size 32, else one
// 128-thread block per (K-group, row) (bs in {64, 128, 256}). Both write the
// same bytes.
static void launchDp4aQuantAct(hipStream_t stream, const __half* A,
                               int8_t* a_qb, float* a_sc, int64_t M, int64_t K,
                               int64_t block_size)
{
    const int64_t k_blocks = (K + block_size - 1) / block_size;
    if (block_size == 32 && dp4aQuantPerGroup()) {
        const int64_t groups = M * k_blocks;
        const unsigned bt = groups < 64 ? 32u : 64u;
        hipLaunchKernelGGL(matmul_nbits_quant_act_i8_g32_kernel,
                           dim3(static_cast<unsigned>((groups + bt - 1) / bt)),
                           dim3(bt), 0, stream, A, a_qb, a_sc,
                           static_cast<int>(M), static_cast<int>(K),
                           static_cast<int>(k_blocks));
    } else {
        hipLaunchKernelGGL(HIP_KERNEL_NAME(matmul_nbits_quant_act_i8_kernel<128>),
                           dim3(static_cast<unsigned>(k_blocks),
                                static_cast<unsigned>(M)),
                           dim3(128), 0,
                           stream, A, a_qb, a_sc, K, block_size, k_blocks);
    }
}

// Public entry: W4A8 dp4a GEMV for M rows (M == 1 is the decode path).
//   A          : fp16 activations [M, K] (row-major, batch==1)
//   B          : packed int4 weights [N, K/2]
//   scales     : fp16 [N, k_blocks]
//   zp_u8      : pre-unpacked uint8 zero points [N, k_blocks] or nullptr (sym)
//   out        : fp16 [M, N]
//   a_qb_scratch/a_scale_scratch : per-session scratch, caller-sized to
//       >= M*K bytes and >= M*k_blocks floats respectively.
// Returns hip status (hipSuccess on success). K must be a multiple of 32.
template <typename ZpT>
static int matmulNbitsDp4aImpl(
    void* stream_v,
    const void* A, const void* B, const void* scales, const void* zp_ptr,
    const void* bias, void* out,
    int64_t M, int64_t N, int64_t K, int64_t block_size,
    void* a_qb_scratch, void* a_scale_scratch)
{
    if (K % 32 != 0) return hipErrorInvalidValue;
    if (M < 1) return hipErrorInvalidValue;
    hipStream_t stream = static_cast<hipStream_t>(stream_v);

    const __half*  Ah   = static_cast<const __half*>(A);
    const uint8_t* Bp   = static_cast<const uint8_t*>(B);
    const __half*  sc   = static_cast<const __half*>(scales);
    const ZpT*     zp   = static_cast<const ZpT*>(zp_ptr);
    const __half*  bi   = static_cast<const __half*>(bias);
    __half*        outp = static_cast<__half*>(out);
    int8_t*        a_qb = static_cast<int8_t*>(a_qb_scratch);
    float*         a_sc = static_cast<float*>(a_scale_scratch);

    // Step 1: dynamic per-group int8 quantization of the activations.
    (void)hipGetLastError();
    launchDp4aQuantAct(stream, Ah, a_qb, a_sc, M, K, block_size);

    // Step 2: dp4a GEMV. Small K at 2..8 rows takes the column-per-thread
    // kernel (see dp4aUseSmallK); M == 1 stays on the single-row launcher and
    // its own tune cache, which is faster at one row.
    if (dp4aUseSmallK(M, K)) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(matmul_nbits_gemv_dp4a_smallk_kernel<ZpT>),
            dim3(static_cast<unsigned>(
                (N + kDp4aSmallKThreads - 1) / kDp4aSmallKThreads)),
            dim3(kDp4aSmallKThreads), 0, stream,
            a_qb, a_sc, Bp, sc, zp, bi, outp,
            static_cast<int>(M), static_cast<int>(N),
            static_cast<int>(K), static_cast<int>(block_size));
    } else if (M == 1) {
        int cfg = getOrTuneDp4aConfig<ZpT>(stream, a_qb, a_sc, Bp, sc, zp, bi,
                                           outp, N, K, block_size);
        launchDp4aConfig<ZpT>(cfg, stream, a_qb, a_sc, Bp, sc, zp, bi, outp,
                              N, K, block_size);
    } else {
        int cfg = getOrTuneDp4aMConfig<ZpT>(stream, a_qb, a_sc, Bp, sc, zp, bi,
                                            outp, M, N, K, block_size);
        launchDp4aMConfig<ZpT>(cfg, stream, a_qb, a_sc, Bp, sc, zp, bi, outp,
                               M, N, K, block_size);
    }
    return hipGetLastError();
}

extern "C" int hip_matmul_nbits_dp4a(
    void* stream_v,
    const void* A, const void* B, const void* scales, const void* zp_u8,
    const void* bias, void* out,
    int64_t M, int64_t N, int64_t K, int64_t block_size,
    void* a_qb_scratch, void* a_scale_scratch)
{
    return matmulNbitsDp4aImpl<uint8_t>(stream_v, A, B, scales, zp_u8, bias,
                                        out, M, N, K, block_size, a_qb_scratch,
                                        a_scale_scratch);
}

extern "C" int hip_matmul_nbits_dp4a_f16zp(
    void* stream_v,
    const void* A, const void* B, const void* scales, const void* zp_fp16,
    const void* bias, void* out,
    int64_t M, int64_t N, int64_t K, int64_t block_size,
    void* a_qb_scratch, void* a_scale_scratch)
{
    if (!zp_fp16)
        return matmulNbitsDp4aImpl<uint8_t>(stream_v, A, B, scales, nullptr,
                                            bias, out, M, N, K, block_size,
                                            a_qb_scratch, a_scale_scratch);
    return matmulNbitsDp4aImpl<__half>(stream_v, A, B, scales, zp_fp16, bias,
                                       out, M, N, K, block_size, a_qb_scratch,
                                       a_scale_scratch);
}

/* -----------------------------------------------------------------------
 * Grouped W4A8 dp4a GEMV (M == 1): weights that all read the same activation
 * row -- a layer's q/k/v projections, or its MLP gate and up -- in one launch
 * behind one activation quantization.
 *
 * Separately, each of those projections pays its own quantization of the same
 * row and its own launch, and at decode both are a fixed cost per call that
 * the GEMV body does not amortize.
 *
 * HIP_MATMUL_GROUP_EPI_CONCAT: segment s writes out[s] = A @ W_s^T. blockIdx.x
 *   walks the segments' column tiles back to back, so every segment keeps the
 *   tile shape it would have had alone.
 * HIP_MATMUL_GROUP_EPI_SILU_MUL: two segments of equal N, gate and up. A block
 *   computes the same columns of both and writes silu(gate) * up, so neither
 *   projection reaches memory. Each half is rounded to fp16 first, the value
 *   the unfused graph hands its Sigmoid and Mul, and groupSiluMul rounds the
 *   rest as that graph does.
 *
 * No bias. Zero points (AWQ-style asymmetric weights) are pre-unpacked uint8
 * [N[s], k_blocks] per segment, as for hip_matmul_nbits_dp4a; HAS_ZP is a
 * template parameter so the symmetric instantiation keeps zero-point indexing
 * out of its inner loop.
 *
 * Concat groups at block_size 32 and K = 2048/4096/8192 run on
 * matmul_nbits_gemv_dp4a_group_wave_kernel below, which has no config. For the
 * rest the launch config is timed on the grouped kernel itself, per group shape
 * (getOrTuneDp4aGroupConfig). Borrowing a segment's single-weight config is
 * not safe: the SiLU form of a wide config computes columns of both weights
 * per block and can run slower than the two separate GEMVs it replaces.
 * ----------------------------------------------------------------------- */

template <typename ZpT = uint8_t>
struct Dp4aGroupArgsT {
    const uint8_t* B[HIP_MATMUL_GROUP_MAX_SEGMENTS];
    const __half*  scales[HIP_MATMUL_GROUP_MAX_SEGMENTS];
    const ZpT*     zp[HIP_MATMUL_GROUP_MAX_SEGMENTS];
    __half*        out[HIP_MATMUL_GROUP_MAX_SEGMENTS];
    int64_t        N[HIP_MATMUL_GROUP_MAX_SEGMENTS];
    // Exclusive end of each segment's column tiles along blockIdx.x.
    int            tile_end[HIP_MATMUL_GROUP_MAX_SEGMENTS];
    int            nseg;
};
using Dp4aGroupArgs = Dp4aGroupArgsT<uint8_t>;

// SiLU(gate) * up as the Sigmoid -> Mul -> Mul graph it replaces computes it
// (and as the non-promoted hip.swiglu does): every node's result is an fp16
// tensor, so the sigmoid and gate * sigmoid are rounded before the next step.
__device__ __forceinline__ __half groupSiluMul(float gate, float up)
{
    const float s = __half2float(__float2half(1.0f / (1.0f + expf(-gate))));
    const float gs = __half2float(__float2half(gate * s));
    return __float2half(gs * up);
}

// Selects a segment's field without indexing the kernarg array by a runtime
// value, which would copy the struct to scratch.
template <typename T>
__device__ __forceinline__ T dp4aGroupPick(const T (&arr)[HIP_MATMUL_GROUP_MAX_SEGMENTS],
                                           int s) {
    static_assert(HIP_MATMUL_GROUP_MAX_SEGMENTS == 4, "extend the select chain");
    return s == 0 ? arr[0] : (s == 1 ? arr[1] : (s == 2 ? arr[2] : arr[3]));
}

template <int BLOCK_SIZE, int TILE_N, int EPI, bool HAS_ZP, typename ZpT = uint8_t>
__global__ __attribute__((amdgpu_waves_per_eu(1, 16)))
void matmul_nbits_gemv_dp4a_group_kernel(
    const int8_t* __restrict__ a_qb,
    const float*  __restrict__ a_scale,
    Dp4aGroupArgsT<ZpT> g, int64_t K, int64_t block_size)
{
    constexpr bool kSilu = (EPI == HIP_MATMUL_GROUP_EPI_SILU_MUL);
    constexpr int  NCOL  = kSilu ? 2 * TILE_N : TILE_N;

    int tile = static_cast<int>(blockIdx.x);
    int seg  = 0;
    if constexpr (!kSilu) {
        while (seg + 1 < g.nseg && tile >= dp4aGroupPick(g.tile_end, seg))
            seg++;
        if (seg > 0)
            tile -= dp4aGroupPick(g.tile_end, seg - 1);
    }
    const int64_t N        = dp4aGroupPick(g.N, seg);
    const int64_t n_base   = static_cast<int64_t>(tile) * TILE_N;
    const int     tid      = threadIdx.x;
    const int64_t k_blocks = (K + block_size - 1) / block_size;
    const int     bs_shift =
        __builtin_ctzll(static_cast<unsigned long long>(block_size));

    const uint8_t* b_rows[NCOL];
    const __half*  s_rows[NCOL];
    [[maybe_unused]] const ZpT* z_rows[HAS_ZP ? NCOL : 1];
#pragma unroll
    for (int c = 0; c < NCOL; c++) {
        const int     s  = kSilu ? (c / TILE_N) : seg;
        const int64_t n  = n_base + (c % TILE_N);
        const int64_t sn = (n < N) ? n : 0;
        b_rows[c] = dp4aGroupPick(g.B, s) + sn * (K / 2);
        s_rows[c] = dp4aGroupPick(g.scales, s) + sn * k_blocks;
        if constexpr (HAS_ZP)
            z_rows[c] = dp4aGroupPick(g.zp, s) + sn * k_blocks;
    }

    float partial[NCOL];
#pragma unroll
    for (int c = 0; c < NCOL; c++)
        partial[c] = 0.0f;

    const int num_u128 = static_cast<int>(K / 32);
    for (int idx = tid; idx < num_u128; idx += BLOCK_SIZE) {
        const int grp = (idx * 32) >> bs_shift;
        const int8_t* aq = a_qb + static_cast<int64_t>(idx) * 32;
        const float a_sc = a_scale[grp];
        int a_lo[4], a_hi[4];
#pragma unroll
        for (int j = 0; j < 4; j++) {
            a_lo[j] = *reinterpret_cast<const int*>(aq + j * 8);
            a_hi[j] = *reinterpret_cast<const int*>(aq + j * 8 + 4);
        }
        int a_sum_q = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            a_sum_q = hipdnn_sudot4(a_lo[j], 0x01010101, a_sum_q);
            a_sum_q = hipdnn_sudot4(a_hi[j], 0x01010101, a_sum_q);
        }

#pragma unroll
        for (int c = 0; c < NCOL; c++) {
            uint4 b = *reinterpret_cast<const uint4*>(&b_rows[c][idx * 16]);
            const unsigned comp[4] = {b.x, b.y, b.z, b.w};
            int dot = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int lo_w = static_cast<int>(comp[j] & 0x0F0F0F0Fu);
                const int hi_w = static_cast<int>((comp[j] >> 4) & 0x0F0F0F0Fu);
                dot = hipdnn_sudot4(a_lo[j], lo_w, dot);
                dot = hipdnn_sudot4(a_hi[j], hi_w, dot);
            }
            const float sv = static_cast<float>(s_rows[c][grp]);
            if constexpr (HAS_ZP && sizeof(ZpT) == 2) {
                const float zv = static_cast<float>(z_rows[c][grp]);
                partial[c] += a_sc * sv *
                              (static_cast<float>(dot) -
                               static_cast<float>(a_sum_q) * zv);
            } else {
                int zv = 8;
                if constexpr (HAS_ZP)
                    zv = static_cast<int>(z_rows[c][grp]);
                partial[c] += a_sc * sv * static_cast<float>(dot - a_sum_q * zv);
            }
        }
    }

    constexpr int WARP_SIZE = HIPDNN_WAVE_SIZE;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    constexpr int NUM_WARPS = (BLOCK_SIZE + WARP_SIZE - 1) / WARP_SIZE;
    constexpr int RED_W = BLOCK_SIZE < WARP_SIZE ? BLOCK_SIZE : WARP_SIZE;

#pragma unroll
    for (int c = 0; c < NCOL; c++)
        for (int offset = RED_W >> 1; offset > 0; offset >>= 1)
            partial[c] += __shfl_down(partial[c], offset);

    if constexpr (BLOCK_SIZE > WARP_SIZE) {
        __shared__ float warp_sums[NCOL * NUM_WARPS];
        if (lane_id == 0) {
#pragma unroll
            for (int c = 0; c < NCOL; c++)
                warp_sums[c * NUM_WARPS + warp_id] = partial[c];
        }
        __syncthreads();
        if (warp_id != 0)
            return;
#pragma unroll
        for (int c = 0; c < NCOL; c++) {
            float val = (lane_id < NUM_WARPS) ? warp_sums[c * NUM_WARPS + lane_id]
                                              : 0.0f;
            for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1)
                val += __shfl_down(val, offset);
            partial[c] = val;
        }
    }
    if (lane_id != 0)
        return;

    __half* out = dp4aGroupPick(g.out, seg);
#pragma unroll
    for (int c = 0; c < TILE_N; c++) {
        const int64_t n = n_base + c;
        if (n >= N)
            break;
        if constexpr (kSilu) {
            const float gate =
                static_cast<float>(static_cast<__half>(partial[c]));
            const float up =
                static_cast<float>(static_cast<__half>(partial[c + TILE_N]));
            out[n] = groupSiluMul(gate, up);
        } else {
            out[n] = static_cast<__half>(partial[c]);
        }
    }
}

template <int BS, int TN, int EPI, bool HAS_ZP, typename ZpT = uint8_t>
static void launchDp4aGroupKernel(hipStream_t stream, const int8_t* a_qb,
                                  const float* a_sc, Dp4aGroupArgsT<ZpT> g,
                                  int64_t K, int64_t bs)
{
    int tiles = 0;
    if (EPI == HIP_MATMUL_GROUP_EPI_SILU_MUL) {
        tiles = static_cast<int>((g.N[0] + TN - 1) / TN);
    } else {
        for (int s = 0; s < g.nseg; s++) {
            tiles += static_cast<int>((g.N[s] + TN - 1) / TN);
            g.tile_end[s] = tiles;
        }
    }
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(
            matmul_nbits_gemv_dp4a_group_kernel<BS, TN, EPI, HAS_ZP, ZpT>),
        dim3(static_cast<unsigned>(tiles)), dim3(BS), 0, stream, a_qb, a_sc,
        g, K, bs);
}

// The config id indexes kGemvConfigs. The SiLU epilogue computes two columns
// per output, so it halves the tile to keep the config's accumulator count.
template <int EPI, bool HAS_ZP, typename ZpT = uint8_t>
static void launchDp4aGroupConfig(int config_id, hipStream_t stream,
                                  const int8_t* a_qb, const float* a_sc,
                                  const Dp4aGroupArgsT<ZpT>& g, int64_t K,
                                  int64_t bs)
{
#define DP4A_GROUP_CASE(ID, BS, TN)                                            \
    case ID: {                                                                 \
        constexpr int kTn =                                                    \
            (EPI == HIP_MATMUL_GROUP_EPI_SILU_MUL && TN > 1) ? TN / 2 : TN;    \
        launchDp4aGroupKernel<BS, kTn, EPI, HAS_ZP, ZpT>(stream, a_qb, a_sc,   \
                                                         g, K, bs);            \
    } break

    switch (config_id) {
        DP4A_GROUP_CASE( 0,  32,  1);  DP4A_GROUP_CASE( 1,  32,  2);
        DP4A_GROUP_CASE( 2,  32,  4);  DP4A_GROUP_CASE( 3,  32,  8);
        DP4A_GROUP_CASE( 4,  64,  1);  DP4A_GROUP_CASE( 5,  64,  2);
        DP4A_GROUP_CASE( 6,  64,  4);  DP4A_GROUP_CASE( 7,  64,  8);
        DP4A_GROUP_CASE( 8,  64, 16);
        DP4A_GROUP_CASE( 9, 128,  1);  DP4A_GROUP_CASE(10, 128,  2);
        DP4A_GROUP_CASE(11, 128,  4);  DP4A_GROUP_CASE(12, 128,  8);
        DP4A_GROUP_CASE(13, 128, 16);
        DP4A_GROUP_CASE(14, 256,  1);  DP4A_GROUP_CASE(15, 256,  2);
        DP4A_GROUP_CASE(16, 256,  4);  DP4A_GROUP_CASE(17, 256,  8);
        DP4A_GROUP_CASE(18, 256, 16);
        DP4A_GROUP_CASE(19, 512,  1);  DP4A_GROUP_CASE(20, 512,  2);
        DP4A_GROUP_CASE(21, 512,  4);  DP4A_GROUP_CASE(22, 512,  8);
        DP4A_GROUP_CASE(23, 512, 16);
        DP4A_GROUP_CASE(24, 1024,  1); DP4A_GROUP_CASE(25, 1024,  2);
        DP4A_GROUP_CASE(26, 1024,  4); DP4A_GROUP_CASE(27, 1024,  8);
        DP4A_GROUP_CASE(28, 1024, 16);
        default: break;
    }
#undef DP4A_GROUP_CASE
}

template <typename ZpT = uint8_t>
static void launchDp4aGroup(int config_id, int epilogue, hipStream_t stream,
                            const int8_t* a_qb, const float* a_sc,
                            const Dp4aGroupArgsT<ZpT>& g, int64_t K, int64_t bs)
{
    const bool silu = (epilogue == HIP_MATMUL_GROUP_EPI_SILU_MUL);
    if constexpr (sizeof(ZpT) == 2) {
        if (silu)
            launchDp4aGroupConfig<HIP_MATMUL_GROUP_EPI_SILU_MUL, true, __half>(
                config_id, stream, a_qb, a_sc, g, K, bs);
        else
            launchDp4aGroupConfig<HIP_MATMUL_GROUP_EPI_CONCAT, true, __half>(
                config_id, stream, a_qb, a_sc, g, K, bs);
    } else {
        if (silu && g.zp[0])
            launchDp4aGroupConfig<HIP_MATMUL_GROUP_EPI_SILU_MUL, true, uint8_t>(
                config_id, stream, a_qb, a_sc, g, K, bs);
        else if (silu)
            launchDp4aGroupConfig<HIP_MATMUL_GROUP_EPI_SILU_MUL, false, uint8_t>(
                config_id, stream, a_qb, a_sc, g, K, bs);
        else if (g.zp[0])
            launchDp4aGroupConfig<HIP_MATMUL_GROUP_EPI_CONCAT, true, uint8_t>(
                config_id, stream, a_qb, a_sc, g, K, bs);
        else
            launchDp4aGroupConfig<HIP_MATMUL_GROUP_EPI_CONCAT, false, uint8_t>(
                config_id, stream, a_qb, a_sc, g, K, bs);
    }
}

/* Concat groups at block_size 32 and K = 2048, 4096 or 8192: one 32-lane
 * block per output row, each lane reading one run of G = K / 1024 consecutive
 * 32-wide blocks (G * 16 weight bytes, its G scales in one vector load) in a
 * single pass.
 *
 * At decode the weights come from DRAM, and the tile kernel above reads them
 * 16 bytes per lane per row with 2-byte scale loads, from 64 to 128 threads
 * per row; cold, it ran 4-8% short of a pure read of the same bytes on a
 * 12k-row group and about 2x slow on a 260-row group at K = 8192, where 260
 * blocks of looping lanes left most of DRAM idle. One run per lane keeps every
 * load of the row in flight at once. */
constexpr int kDp4aGroupWaveLanes = 32;

// G elements of T at p (G * sizeof(T) bytes, aligned to that size up to 16)
// in as few vector loads as that allows.
template <typename T, int G>
__device__ __forceinline__ void dp4aGroupWaveLoad(const T* p, T (&out)[G])
{
    constexpr int kBytes = G * static_cast<int>(sizeof(T));
    if constexpr (kBytes >= 16) {
        static_assert(kBytes % 16 == 0, "run must be whole 16-byte loads");
#pragma unroll
        for (int i = 0; i < kBytes / 16; i++) {
            const uint4 v = reinterpret_cast<const uint4*>(p)[i];
            __builtin_memcpy(reinterpret_cast<char*>(out) + 16 * i, &v, 16);
        }
    } else if constexpr (kBytes == 8) {
        const uint2 v = *reinterpret_cast<const uint2*>(p);
        __builtin_memcpy(out, &v, 8);
    } else if constexpr (kBytes == 4) {
        const unsigned v = *reinterpret_cast<const unsigned*>(p);
        __builtin_memcpy(out, &v, 4);
    } else {
        static_assert(kBytes == 2, "unsupported run");
        const unsigned short v = *reinterpret_cast<const unsigned short*>(p);
        __builtin_memcpy(out, &v, 2);
    }
}

template <int G, bool HAS_ZP>
__global__ __launch_bounds__(kDp4aGroupWaveLanes)
void matmul_nbits_gemv_dp4a_group_wave_kernel(
    const int8_t* __restrict__ a_qb,
    const float*  __restrict__ a_scale,
    Dp4aGroupArgs g, int64_t K)
{
    int64_t n = blockIdx.x;
    int seg = 0;
    while (seg + 1 < g.nseg && n >= dp4aGroupPick(g.tile_end, seg))
        seg++;
    if (seg > 0)
        n -= dp4aGroupPick(g.tile_end, seg - 1);
    const int64_t k_blocks = K / 32;
    const int g0 = static_cast<int>(threadIdx.x) * G;

    uint4 w[G];
    const uint4* b = reinterpret_cast<const uint4*>(
        dp4aGroupPick(g.B, seg) + n * (K / 2)) + g0;
#pragma unroll
    for (int q = 0; q < G; q++)
        w[q] = b[q];
    __half sh[G];
    dp4aGroupWaveLoad(dp4aGroupPick(g.scales, seg) + n * k_blocks + g0, sh);
    [[maybe_unused]] uint8_t zp[G];
    if constexpr (HAS_ZP)
        dp4aGroupWaveLoad(dp4aGroupPick(g.zp, seg) + n * k_blocks + g0, zp);
    float asc[G];
    dp4aGroupWaveLoad(a_scale + g0, asc);

    float part = 0.0f;
#pragma unroll
    for (int q = 0; q < G; q++) {
        // The quantized row stores each 8-element run as its even then its
        // odd elements, matching the low and high nibbles of a weight word.
        const int4* ap = reinterpret_cast<const int4*>(a_qb) + 2 * (g0 + q);
        const int4 x0 = ap[0], x1 = ap[1];
        const int a_lo[4] = {x0.x, x0.z, x1.x, x1.z};
        const int a_hi[4] = {x0.y, x0.w, x1.y, x1.w};
        const unsigned comp[4] = {w[q].x, w[q].y, w[q].z, w[q].w};
        int dot = 0, a_sum = 0;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            dot = hipdnn_sudot4(a_lo[j], static_cast<int>(comp[j] & 0x0F0F0F0Fu), dot);
            dot = hipdnn_sudot4(a_hi[j], static_cast<int>((comp[j] >> 4) & 0x0F0F0F0Fu), dot);
            a_sum = hipdnn_sudot4(a_lo[j], 0x01010101, a_sum);
            a_sum = hipdnn_sudot4(a_hi[j], 0x01010101, a_sum);
        }
        const int zv = HAS_ZP ? static_cast<int>(zp[q]) : 8;
        part += asc[q] * __half2float(sh[q]) * static_cast<float>(dot - a_sum * zv);
    }
#pragma unroll
    for (int offset = kDp4aGroupWaveLanes / 2; offset > 0; offset >>= 1)
        part += __shfl_xor(part, offset, kDp4aGroupWaveLanes);
    if (threadIdx.x == 0)
        dp4aGroupPick(g.out, seg)[n] = static_cast<__half>(part);
}

// Runs the group on the wave kernel when its shape and pointers allow; false
// leaves it to the tile kernel.
static bool launchDp4aGroupWave(hipStream_t stream, const int8_t* a_qb,
                                const float* a_sc, Dp4aGroupArgs g, int64_t K,
                                int64_t bs, int epilogue)
{
    const int64_t G = K / (32 * kDp4aGroupWaveLanes);
    if (epilogue != HIP_MATMUL_GROUP_EPI_CONCAT || bs != 32 ||
        K != 32 * kDp4aGroupWaveLanes * G || (G != 2 && G != 4 && G != 8))
        return false;
    auto aligned = [](const void* p, int64_t a) {
        return reinterpret_cast<uintptr_t>(p) % static_cast<uintptr_t>(a) == 0;
    };
    const bool has_zp = g.zp[0] != nullptr;
    bool ok = aligned(a_qb, 16) && aligned(a_sc, G * 4 < 16 ? G * 4 : 16);
    int rows = 0;
    for (int s = 0; s < g.nseg; s++) {
        ok = ok && aligned(g.B[s], 16) && aligned(g.scales[s], 2 * G) &&
             (!has_zp || aligned(g.zp[s], G));
        rows += static_cast<int>(g.N[s]);
        g.tile_end[s] = rows;
    }
    if (!ok)
        return false;
    const dim3 grid(static_cast<unsigned>(rows)), block(kDp4aGroupWaveLanes);
#define DP4A_GROUP_WAVE(GV, ZP)                                                \
    hipLaunchKernelGGL(                                                        \
        HIP_KERNEL_NAME(matmul_nbits_gemv_dp4a_group_wave_kernel<GV, ZP>),     \
        grid, block, 0, stream, a_qb, a_sc, g, K)
    if (G == 2 && has_zp)       DP4A_GROUP_WAVE(2, true);
    else if (G == 2)            DP4A_GROUP_WAVE(2, false);
    else if (G == 4 && has_zp)  DP4A_GROUP_WAVE(4, true);
    else if (G == 4)            DP4A_GROUP_WAVE(4, false);
    else if (has_zp)            DP4A_GROUP_WAVE(8, true);
    else                        DP4A_GROUP_WAVE(8, false);
#undef DP4A_GROUP_WAVE
    return true;
}

// {epilogue, has_zp, N0, N1, N2, N3 (0 when absent), K, block_size}. A model
// has a few group shapes, and the lookup runs on every grouped launch, so this
// is a linear scan over trivially comparable keys rather than a string-keyed
// map.
using Dp4aGroupKey = std::array<int64_t, 8>;
static std::vector<std::pair<Dp4aGroupKey, int>> dp4a_group_cache;
static std::mutex dp4a_group_tune_mutex;

static const int* findDp4aGroupConfig(const Dp4aGroupKey& key) {
    for (const auto& e : dp4a_group_cache)
        if (e.first == key)
            return &e.second;
    return nullptr;
}

// Seeded with the widest segment's single-weight config.
// HIPDNN_EP_MATMUL_DP4A_CFG takes the seed as is, as it pins every other dp4a
// GEMV. Otherwise the candidates are timed, in lookup mode too: the LUT has no
// group shapes, and decode measured slower on the seed alone than on the timed
// pick. Another config replaces the seed only when at least 5% faster, so a
// shape whose candidates time within noise keeps the same config, and the same
// summation order, from run to run. Segment order follows the graph, so the
// seed is the widest segment's rather than the first's: a narrow first
// segment's config can leave the whole group slow yet under the 0.1 ms
// floor below, where no candidate is timed.
//
// How it times matters more than what it times; each rule below was a
// misranking measured in the model:
//  - Cold, as at decode, but evicted by reading (gemvEvictRead), not memset.
//  - Interleaved: every round times each candidate once from a rotating start,
//    and a candidate scores its median round. Timed in back-to-back sweeps,
//    one kernel ranked differently under two config ids.
//  - Configs that compile to the same kernel are timed once (the SiLU form
//    halves tile_n, so tile_n 1 and 2 coincide).
//  - On a private stream: recording timing events on the inference stream
//    slowed every later decode step.
//  - Groups whose seed runs under 0.1 ms keep it: there the Windows event
//    timer's noise is comparable to the differences being ranked.
template <typename ZpT = uint8_t>
static int getOrTuneDp4aGroupConfig(hipStream_t stream, const int8_t* a_qb,
                                    const float* a_sc,
                                    const Dp4aGroupArgsT<ZpT>& g,
                                    int64_t K, int64_t bs, int epilogue)
{
    const int64_t zp_mode = g.zp[0] ? static_cast<int64_t>(sizeof(ZpT)) : 0;
    const Dp4aGroupKey key{epilogue, zp_mode, g.N[0], g.N[1],
                           g.nseg > 2 ? g.N[2] : 0, g.nseg > 3 ? g.N[3] : 0,
                           K, bs};
    {
        std::lock_guard<std::mutex> lock(dp4a_group_tune_mutex);
        if (const int* hit = findDp4aGroupConfig(key))
            return *hit;
    }

    int w = 0;
    for (int s = 1; s < g.nseg; s++)
        if (g.N[s] > g.N[w])
            w = s;
    const int seed = getOrTuneDp4aConfig<ZpT>(stream, a_qb, a_sc, g.B[w],
                                              g.scales[w], g.zp[w], nullptr,
                                              g.out[w], g.N[w], K, bs);

    std::lock_guard<std::mutex> lock(dp4a_group_tune_mutex);
    if (const int* hit = findDp4aGroupConfig(key))
        return *hit;
    if (dp4aConfigOverride() >= 0) {
        dp4a_group_cache.emplace_back(key, seed);
        return seed;
    }

    (void)hipStreamSynchronize(stream);
    // Attribute a failure below to the tuning launches, not an earlier kernel.
    (void)hipGetLastError();
    hipStream_t ts = nullptr;
    if (hipStreamCreateWithFlags(&ts, hipStreamNonBlocking) != hipSuccess)
        ts = stream;
    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0);
    hipEventCreate(&ev1);
    void* evict = gemvEvictReadAlloc(ts);
    auto time_once = [&](int cid) {
        gemvEvictRead(evict, ts);
        hipEventRecord(ev0, ts);
        launchDp4aGroup<ZpT>(cid, epilogue, ts, a_qb, a_sc, g, K, bs);
        hipEventRecord(ev1, ts);
        hipEventSynchronize(ev1);
        float ms = 0.0f;
        hipEventElapsedTime(&ms, ev0, ev1);
        return ms;
    };

    settleClock(ev0, ev1, ts, [&] {
        launchDp4aGroup<ZpT>(seed, epilogue, ts, a_qb, a_sc, g, K, bs);
    });
    constexpr int kSeedSamples = 9;
    float seed_samples[kSeedSamples];
    for (int i = 0; i < kSeedSamples; i++)
        seed_samples[i] = time_once(seed);
    std::nth_element(seed_samples, seed_samples + kSeedSamples / 2,
                     seed_samples + kSeedSamples);

    auto kernel_id = [&](int cid) {
        int tn = kGemvConfigs[cid].tile_n;
        if (epilogue == HIP_MATMUL_GROUP_EPI_SILU_MUL && tn > 1)
            tn /= 2;
        return kGemvConfigs[cid].threads * 64 + tn;
    };
    std::vector<int> cand{seed};
    if (seed_samples[kSeedSamples / 2] >= 0.1f) {
        for (int cid = 0; cid < kNumGemvConfigs; cid++) {
            bool dup = false;
            for (int c : cand)
                dup = dup || kernel_id(c) == kernel_id(cid);
            if (!dup)
                cand.push_back(cid);
        }
    }

    int best_id = seed;
    float seed_ms = seed_samples[kSeedSamples / 2];
    float best_ms = seed_ms;
    if (cand.size() > 1) {
        constexpr int kRounds = 11;
        const int nc = static_cast<int>(cand.size());
        std::vector<float> samples(static_cast<size_t>(nc) * kRounds);
        for (int c : cand)
            launchDp4aGroup<ZpT>(c, epilogue, ts, a_qb, a_sc, g, K, bs);
        for (int r = 0; r < kRounds; r++)
            for (int j = 0; j < nc; j++) {
                const int c = (j + r) % nc;
                samples[static_cast<size_t>(c) * kRounds + r] = time_once(cand[c]);
            }
        std::vector<float> med(nc);
        for (int c = 0; c < nc; c++) {
            float* s = &samples[static_cast<size_t>(c) * kRounds];
            std::nth_element(s, s + kRounds / 2, s + kRounds);
            med[c] = s[kRounds / 2];
            MATMUL_NBITS_AUTOTUNE_LOG(
                "[custom_kernels]   dp4a group config[%2d] threads=%4d tile_n=%2d "
                ": %.4f ms\n",
                cand[c], kGemvConfigs[cand[c]].threads,
                kGemvConfigs[cand[c]].tile_n, med[c]);
        }
        seed_ms = best_ms = med[0];
        for (int c = 1; c < nc; c++) {
            if (med[c] < best_ms) {
                best_ms = med[c];
                best_id = cand[c];
            }
        }
        if (best_ms > seed_ms * 0.95f)
            best_id = seed;
    }

    (void)hipStreamSynchronize(ts);
    // Timings from a failed launch rank nothing; keep the seed.
    const hipError_t tune_err = hipGetLastError();
    if (tune_err != hipSuccess) {
        fprintf(stderr,
                "[custom_kernels] dp4a group autotune launch failed (%s); "
                "keeping config[%d]\n",
                hipGetErrorString(tune_err), seed);
        best_id = seed;
    }
    if (evict)
        hipFree(evict);
    if (ts != stream)
        (void)hipStreamDestroy(ts);
    hipEventDestroy(ev0);
    hipEventDestroy(ev1);

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] dp4a group autotune: epi=%d zp=%d "
        "N=%lld+%lld+%lld+%lld K=%lld bs=%lld seed config[%d] %.4f ms -> "
        "config[%d] threads=%d tile_n=%d %.4f ms\n",
        epilogue, static_cast<int>(key[1]), (long long)key[2],
        (long long)key[3], (long long)key[4], (long long)key[5],
        (long long)K, (long long)bs, seed, seed_ms, best_id,
        kGemvConfigs[best_id].threads, kGemvConfigs[best_id].tile_n,
        best_id == seed ? seed_ms : best_ms);

    dp4a_group_cache.emplace_back(key, best_id);
    return best_id;
}

extern "C" int hip_matmul_nbits_quant_act_i8(
    void* stream_v, const void* A, int64_t M, int64_t K, int64_t block_size,
    void* a_qb_scratch, void* a_scale_scratch)
{
    if (K % 32 != 0 || M < 1 || block_size <= 0) return hipErrorInvalidValue;
    hipStream_t stream = static_cast<hipStream_t>(stream_v);
    const int64_t k_blocks = (K + block_size - 1) / block_size;
    (void)hipGetLastError();
    hipLaunchKernelGGL(HIP_KERNEL_NAME(matmul_nbits_quant_act_i8_kernel<128>),
                       dim3(static_cast<unsigned>(k_blocks),
                            static_cast<unsigned>(M)),
                       dim3(128), 0, stream, static_cast<const __half*>(A),
                       static_cast<int8_t*>(a_qb_scratch),
                       static_cast<float*>(a_scale_scratch), K, block_size,
                       k_blocks);
    return hipGetLastError();
}

template <typename ZpT>
static int matmulNbitsDp4aGroupImpl(
    void* stream_v, const void* A, int nseg, const void* const* B,
    const void* const* scales, const void* const* zp_ptr, void* const* out,
    const int64_t* N, int64_t K, int64_t block_size, int epilogue,
    int quantize_a, void* a_qb_scratch, void* a_scale_scratch)
{
    // The kernel reads one activation scale per 32-wide K step, indexed by a
    // shift of block_size.
    if (K % 32 != 0 || block_size < 32 || (block_size & (block_size - 1)) ||
        K % block_size != 0 || nseg < 1 || nseg > HIP_MATMUL_GROUP_MAX_SEGMENTS)
        return hipErrorInvalidValue;
    if (epilogue == HIP_MATMUL_GROUP_EPI_SILU_MUL && (nseg != 2 || N[0] != N[1]))
        return hipErrorInvalidValue;
    if (epilogue != HIP_MATMUL_GROUP_EPI_CONCAT &&
        epilogue != HIP_MATMUL_GROUP_EPI_SILU_MUL)
        return hipErrorInvalidValue;
    hipStream_t stream = static_cast<hipStream_t>(stream_v);
    int8_t* a_qb = static_cast<int8_t*>(a_qb_scratch);
    float*  a_sc = static_cast<float*>(a_scale_scratch);

    if (quantize_a) {
        int rc = hip_matmul_nbits_quant_act_i8(stream_v, A, 1, K, block_size,
                                               a_qb_scratch, a_scale_scratch);
        if (rc != hipSuccess) return rc;
    }

    const bool has_zp = zp_ptr && zp_ptr[0];
    Dp4aGroupArgsT<ZpT> g{};
    g.nseg = nseg;
    for (int s = 0; s < nseg; s++) {
        g.B[s]      = static_cast<const uint8_t*>(B[s]);
        g.scales[s] = static_cast<const __half*>(scales[s]);
        g.zp[s]     = has_zp ? static_cast<const ZpT*>(zp_ptr[s]) : nullptr;
        g.out[s]    = static_cast<__half*>(out[s]);
        g.N[s]      = N[s];
        if (has_zp && !g.zp[s])
            return hipErrorInvalidValue;
    }

    // A pinned config (HIPDNN_EP_MATMUL_DP4A_CFG) keeps the tile kernel.
    if constexpr (sizeof(ZpT) == 1) {
        if (dp4aConfigOverride() < 0) {
            (void)hipGetLastError();
            if (launchDp4aGroupWave(stream, a_qb, a_sc, g, K, block_size,
                                    epilogue))
                return hipGetLastError();
        }
    }
    const int cfg = getOrTuneDp4aGroupConfig<ZpT>(stream, a_qb, a_sc, g, K,
                                                  block_size, epilogue);
    (void)hipGetLastError();
    launchDp4aGroup<ZpT>(cfg, epilogue, stream, a_qb, a_sc, g, K, block_size);
    return hipGetLastError();
}

extern "C" int hip_matmul_nbits_dp4a_group(
    void* stream_v, const void* A, int nseg, const void* const* B,
    const void* const* scales, const void* const* zp_u8, void* const* out,
    const int64_t* N, int64_t K, int64_t block_size, int epilogue,
    int quantize_a, void* a_qb_scratch, void* a_scale_scratch)
{
    return matmulNbitsDp4aGroupImpl<uint8_t>(
        stream_v, A, nseg, B, scales, zp_u8, out, N, K, block_size, epilogue,
        quantize_a, a_qb_scratch, a_scale_scratch);
}

extern "C" int hip_matmul_nbits_dp4a_group_f16zp(
    void* stream_v, const void* A, int nseg, const void* const* B,
    const void* const* scales, const void* const* zp_fp16, void* const* out,
    const int64_t* N, int64_t K, int64_t block_size, int epilogue,
    int quantize_a, void* a_qb_scratch, void* a_scale_scratch)
{
    if (!zp_fp16 || !zp_fp16[0])
        return matmulNbitsDp4aGroupImpl<uint8_t>(
            stream_v, A, nseg, B, scales, nullptr, out, N, K, block_size,
            epilogue, quantize_a, a_qb_scratch, a_scale_scratch);
    return matmulNbitsDp4aGroupImpl<__half>(
        stream_v, A, nseg, B, scales, zp_fp16, out, N, K, block_size, epilogue,
        quantize_a, a_qb_scratch, a_scale_scratch);
}

/* -----------------------------------------------------------------------
 * Grouped W4A8 dp4a GEMV at 2..8 rows: a speculative verify call.
 *
 * The grouped kernel above serves one row. With more rows every segment used
 * to go back through hip_matmul_nbits_dp4a, which quantizes the same rows
 * again and launches its own GEMV: 2 * nseg launches for a group, against two
 * here (one quantization of the M rows, one GEMV over every segment).
 *
 * The body is matmul_nbits_gemv_dp4a_kernel<BS, TN, TM> with the segment taken
 * from blockIdx.x as in the one-row grouped kernel. The split of K across a
 * block's threads, the per-chunk expression and the reduction are that
 * kernel's, and the block size is the one the per-segment path launches in
 * lookup mode (dp4aRowThreads), so a segment's output is the same, bit for
 * bit: TILE_N only decides which block a column is computed in. TILE_M >= M,
 * a single row tile, so every weight is read once.
 *
 * Zero points are a run-time branch here because that kernel's are. With the
 * branch a K step is several basic blocks and its loads (activations, weights,
 * scales) are all issued before the dot products. As one block (zero points
 * as a template parameter) the compiler interleaves them to save registers,
 * 13 waits per step against 5, and the weight scales, which are cold, come
 * back after the weights instead of with them. Per group at 8 rows (us),
 * template parameter -> branch: 131.9 -> 103.4 on 8192 + 4096 x 2048,
 * 116.2 -> 90.2 on 5120 + 640 + 4096 x 2048, 23.9 -> 21.3 on 256 + 4 x 8192.
 *
 * SILU (HIP_MATMUL_GROUP_EPI_SILU_MUL): a block computes TILE_N columns of
 * both the gate (segment 0) and the up (segment 1) projection and writes
 * silu(gate) * up to out[0], each half rounded to fp16 first as the
 * per-segment path stores it, so the result is that path's (two GEMVs and
 * hip_matmul_nbits_silu_mul) bit for bit.
 * ----------------------------------------------------------------------- */
static constexpr int kDp4aGroupRowsMaxM = 8;

template <int BLOCK_SIZE, int TILE_N, int TILE_M, bool SILU, typename ZpT = uint8_t>
__global__
__attribute__((amdgpu_waves_per_eu(DP4A_WAVES_MIN(TILE_M),
                                   DP4A_WAVES_MAX(TILE_M))))
void matmul_nbits_gemv_dp4a_group_rows_kernel(
    const int8_t* __restrict__ a_qb,
    const float*  __restrict__ a_scale,
    Dp4aGroupArgsT<ZpT> g, int M, int64_t K, int64_t block_size)
{
    constexpr int NCOL = SILU ? 2 * TILE_N : TILE_N;
    int tile = static_cast<int>(blockIdx.x);
    int seg  = 0;
    if constexpr (!SILU) {
        while (seg + 1 < g.nseg && tile >= dp4aGroupPick(g.tile_end, seg))
            seg++;
        if (seg > 0)
            tile -= dp4aGroupPick(g.tile_end, seg - 1);
    }
    const int64_t  N      = dp4aGroupPick(g.N, seg);
    const uint8_t* B      = dp4aGroupPick(g.B, seg);
    const __half*  scales = dp4aGroupPick(g.scales, seg);
    const ZpT*     zp     = dp4aGroupPick(g.zp, seg);
    __half*        output = dp4aGroupPick(g.out, seg);
    // Tested at run time, as in the single-weight kernel, and not a template
    // parameter as in the one-row grouped kernel: the branch is what keeps
    // every load of a K step ahead of its arithmetic (see the comment above).
    const bool has_zp = (zp != nullptr);

    const int64_t n_base   = static_cast<int64_t>(tile) * TILE_N;
    const int     tid      = threadIdx.x;
    const int64_t k_blocks = (K + block_size - 1) / block_size;
    const int     bs_shift =
        __builtin_ctzll(static_cast<unsigned long long>(block_size));
    const int     rows     = M < TILE_M ? M : TILE_M;

    // Columns past N alias the tile's first column and are dropped at the
    // store, as in the single-weight kernel.
    auto col_idx = [&](int tn) __attribute__((always_inline)) -> int64_t {
        return n_base + ((n_base + tn < N) ? tn : 0);
    };

    // Column c of the block: weight column col_idx(c % TILE_N) of segment
    // c / TILE_N under SILU, of `seg` otherwise. Picked with a compile-time
    // index so the kernarg array is never indexed by a run-time value.
    auto seg_B = [&](int c) __attribute__((always_inline)) -> const uint8_t* {
        if constexpr (SILU) return c < TILE_N ? g.B[0] : g.B[1];
        return B;
    };
    auto seg_scales = [&](int c) __attribute__((always_inline)) -> const __half* {
        if constexpr (SILU) return c < TILE_N ? g.scales[0] : g.scales[1];
        return scales;
    };
    auto seg_zp = [&](int c) __attribute__((always_inline)) -> const ZpT* {
        if constexpr (SILU) return c < TILE_N ? g.zp[0] : g.zp[1];
        return zp;
    };

    float partial[TILE_M][NCOL];
#pragma unroll
    for (int tm = 0; tm < TILE_M; tm++)
#pragma unroll
        for (int tn = 0; tn < NCOL; tn++)
            partial[tm][tn] = 0.0f;

    const int num_u128 = static_cast<int>(K / 32);
    for (int idx = tid; idx < num_u128; idx += BLOCK_SIZE) {
        const int grp = (idx * 32) >> bs_shift;

        // Rows past M alias row 0 and are dropped at the store: the row loop
        // has to stay a compile-time unroll or partial[][] spills to scratch.
        int   a_lo[TILE_M][4], a_hi[TILE_M][4];
        int   a_sum_q[TILE_M];
        float a_sc[TILE_M];
#pragma unroll
        for (int tm = 0; tm < TILE_M; tm++) {
            const int64_t m = (tm < rows) ? tm : 0;
            const int8_t* aq = a_qb + m * K + static_cast<int64_t>(idx) * 32;
            a_sc[tm] = a_scale[m * k_blocks + grp];
#pragma unroll
            for (int j = 0; j < 4; j++) {
                a_lo[tm][j] = *reinterpret_cast<const int*>(aq + j * 8);
                a_hi[tm][j] = *reinterpret_cast<const int*>(aq + j * 8 + 4);
            }
            int s = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                s = hipdnn_sudot4(a_lo[tm][j], 0x01010101, s);
                s = hipdnn_sudot4(a_hi[tm][j], 0x01010101, s);
            }
            a_sum_q[tm] = s;
        }

#pragma unroll
        for (int c = 0; c < NCOL; c++) {
            const int64_t n = col_idx(c % TILE_N);
            uint4 b = *reinterpret_cast<const uint4*>(&(seg_B(c) + n * (K / 2))[idx * 16]);
            const unsigned comp[4] = {b.x, b.y, b.z, b.w};
            int dot[TILE_M];
#pragma unroll
            for (int tm = 0; tm < TILE_M; tm++) dot[tm] = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int lo_w = static_cast<int>(comp[j] & 0x0F0F0F0Fu);
                const int hi_w = static_cast<int>((comp[j] >> 4) & 0x0F0F0F0Fu);
#pragma unroll
                for (int tm = 0; tm < TILE_M; tm++) {
                    dot[tm] = hipdnn_sudot4(a_lo[tm][j], lo_w, dot[tm]);
                    dot[tm] = hipdnn_sudot4(a_hi[tm][j], hi_w, dot[tm]);
                }
            }
            const float sv = static_cast<float>((seg_scales(c) + n * k_blocks)[grp]);
            if constexpr (sizeof(ZpT) == 2) {
                const float zv = has_zp
                                     ? static_cast<float>(seg_zp(c)[n * k_blocks + grp])
                                     : 8.0f;
#pragma unroll
                for (int tm = 0; tm < TILE_M; tm++)
                    partial[tm][c] += a_sc[tm] * sv *
                                      (static_cast<float>(dot[tm]) -
                                       static_cast<float>(a_sum_q[tm]) * zv);
            } else {
                const int zv = has_zp
                                   ? static_cast<int>(seg_zp(c)[n * k_blocks + grp])
                                   : 8;
#pragma unroll
                for (int tm = 0; tm < TILE_M; tm++)
                    partial[tm][c] += a_sc[tm] * sv *
                                      static_cast<float>(dot[tm] - a_sum_q[tm] * zv);
            }
        }
    }

    constexpr int WARP_SIZE = HIPDNN_WAVE_SIZE;
    const int warp_id   = tid / WARP_SIZE;
    const int lane_id   = tid % WARP_SIZE;
    constexpr int NUM_WARPS = (BLOCK_SIZE + WARP_SIZE - 1) / WARP_SIZE;
    constexpr int RED_W = BLOCK_SIZE < WARP_SIZE ? BLOCK_SIZE : WARP_SIZE;

#pragma unroll
    for (int tm = 0; tm < TILE_M; tm++) {
#pragma unroll
        for (int tn = 0; tn < NCOL; tn++) {
            for (int offset = RED_W >> 1; offset > 0; offset >>= 1)
                partial[tm][tn] += __shfl_down(partial[tm][tn], offset);
        }
    }

    // Lane 0 of warp 0 holds the block's column sums in partial[][].
    auto store = [&]() __attribute__((always_inline)) -> void {
#pragma unroll
        for (int tm = 0; tm < TILE_M; tm++) {
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++) {
                const int64_t n = n_base + tn;
                if (tm >= rows || n >= N) continue;
                __half v;
                if constexpr (SILU) {
                    v = groupSiluMul(
                        static_cast<float>(static_cast<__half>(partial[tm][tn])),
                        static_cast<float>(
                            static_cast<__half>(partial[tm][tn + TILE_N])));
                } else {
                    v = static_cast<__half>(partial[tm][tn]);
                }
                output[static_cast<int64_t>(tm) * N + n] = v;
            }
        }
    };

    if constexpr (BLOCK_SIZE <= WARP_SIZE) {
        if (lane_id == 0)
            store();
    } else {
        __shared__ float warp_sums[TILE_M * NCOL * NUM_WARPS];
        if (lane_id == 0) {
#pragma unroll
            for (int tm = 0; tm < TILE_M; tm++)
#pragma unroll
                for (int tn = 0; tn < NCOL; tn++)
                    warp_sums[(tm * NCOL + tn) * NUM_WARPS + warp_id] =
                        partial[tm][tn];
        }
        __syncthreads();
        if (warp_id == 0) {
#pragma unroll
            for (int tm = 0; tm < TILE_M; tm++) {
#pragma unroll
                for (int tn = 0; tn < NCOL; tn++) {
                    float val =
                        (lane_id < NUM_WARPS)
                            ? warp_sums[(tm * NCOL + tn) * NUM_WARPS + lane_id]
                            : 0.0f;
                    for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1)
                        val += __shfl_down(val, offset);
                    partial[tm][tn] = val;
                }
            }
            if (lane_id == 0)
                store();
        }
    }
}

template <int BS, int TN, int TM, bool SILU, typename ZpT = uint8_t>
static void launchDp4aGroupRowsKernel(hipStream_t stream, const int8_t* a_qb,
                                      const float* a_sc, Dp4aGroupArgsT<ZpT> g,
                                      int M, int64_t K, int64_t bs)
{
    int tiles = 0;
    if constexpr (SILU) {
        tiles = static_cast<int>((g.N[0] + TN - 1) / TN);
    } else {
        for (int s = 0; s < g.nseg; s++) {
            tiles += static_cast<int>((g.N[s] + TN - 1) / TN);
            g.tile_end[s] = tiles;
        }
    }
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(
            matmul_nbits_gemv_dp4a_group_rows_kernel<BS, TN, TM, SILU, ZpT>),
        dim3(static_cast<unsigned>(tiles)), dim3(BS), 0, stream, a_qb, a_sc,
        g, M, K, bs);
}

// tile_m: the smallest of 2, 3, 4, 6, 8 that holds the rows, so the weights
// are read once (getOrTuneDp4aMConfig's lookup-mode rule). tile_n: 2. That rule
// takes 4 at 3..4 rows because its table has no {2, 4} tile; on every group
// measured 2 is the faster one (us per group at 3 rows, {64, 4, 4} ->
// {64, 2, 4}: 90.1 -> 84.8 on 8192 + 4096 x 2048, 81.4 -> 75.3 on
// 5120 + 640 + 4096, 20.7 -> 18.8 on 256 + 512 + 512 + 1, 21.0 -> 18.8 on
// 256 + 4 x 8192). SILU computes a column of both weights per output column,
// so it takes tile_n 1 for the same accumulator count.
template <int BS, bool SILU, typename ZpT = uint8_t>
static void launchDp4aGroupRowsTile(hipStream_t stream, const int8_t* a_qb,
                                    const float* a_sc,
                                    const Dp4aGroupArgsT<ZpT>& g,
                                    int M, int64_t K, int64_t bs)
{
    static const bool tile3 = dp4aEnvInt("HIPDNN_EP_MATMUL_DP4A_TILE3", 1) != 0;
    constexpr int TN = SILU ? 1 : 2;
    if (M <= 2)
        launchDp4aGroupRowsKernel<BS, TN, 2, SILU, ZpT>(stream, a_qb, a_sc, g, M, K, bs);
    else if (M == 3 && tile3)
        launchDp4aGroupRowsKernel<BS, TN, 3, SILU, ZpT>(stream, a_qb, a_sc, g, M, K, bs);
    else if (M <= 4)
        launchDp4aGroupRowsKernel<BS, TN, 4, SILU, ZpT>(stream, a_qb, a_sc, g, M, K, bs);
    else if (M <= 6)
        launchDp4aGroupRowsKernel<BS, TN, 6, SILU, ZpT>(stream, a_qb, a_sc, g, M, K, bs);
    else
        launchDp4aGroupRowsKernel<BS, TN, 8, SILU, ZpT>(stream, a_qb, a_sc, g, M, K, bs);
}

// Threads: dp4aRowThreads, the block size the per-segment path launches for
// these rows and this K, so a segment's output is the same bit for bit. A
// wide K feeding few columns is a hyper-connection's down projection
// (256 + 4 x 8192, 80 groups per call in the model measured). Per group (us), 64
// threads -> that block size: 18.0 -> 13.3 at 2 rows and 18.8 -> 14.2 at 4 on
// 256 + 4 x 8192, 53.8 -> 39.8 and 54.7 -> 41.4 on 2048 + 512 x 4096. More
// threads than chunks only lengthen the reduction: at K = 2048, 128 threads
// cost 20.7 -> 21.8 at 3 rows on 256 + 512 + 512 + 1.
template <bool SILU, typename ZpT = uint8_t>
static void launchDp4aGroupRows(hipStream_t stream, const int8_t* a_qb,
                                const float* a_sc, const Dp4aGroupArgsT<ZpT>& g,
                                int M, int64_t K, int64_t bs)
{
    const int threads = dp4aRowThreads(M, K);
    if (threads == 256)
        launchDp4aGroupRowsTile<256, SILU, ZpT>(stream, a_qb, a_sc, g, M, K, bs);
    else if (threads == 128)
        launchDp4aGroupRowsTile<128, SILU, ZpT>(stream, a_qb, a_sc, g, M, K, bs);
    else
        launchDp4aGroupRowsTile<64, SILU, ZpT>(stream, a_qb, a_sc, g, M, K, bs);
}

extern "C" int hip_matmul_nbits_dp4a_group_rows_supported(
    int64_t M, int64_t K, int64_t block_size)
{
    if (M < 2 || M > kDp4aGroupRowsMaxM)
        return 0;
    if (K <= 0 || K % 32 != 0 || block_size < 32 ||
        (block_size & (block_size - 1)) || K % block_size != 0)
        return 0;
    // Small K: the per-segment path runs its column-per-thread kernel there,
    // which is the faster one (dp4aUseSmallK).
    return dp4aUseSmallK(M, K) ? 0 : 1;
}

template <typename ZpT>
static int matmulNbitsDp4aGroupRowsImpl(
    void* stream_v, const void* A, int64_t M, int nseg, const void* const* B,
    const void* const* scales, const void* const* zp_ptr, void* const* out,
    const int64_t* N, int64_t K, int64_t block_size, int epilogue,
    int quantize_a, void* a_qb_scratch, void* a_scale_scratch)
{
    const bool silu = (epilogue == HIP_MATMUL_GROUP_EPI_SILU_MUL);
    if (nseg < 1 || nseg > HIP_MATMUL_GROUP_MAX_SEGMENTS ||
        !hip_matmul_nbits_dp4a_group_rows_supported(M, K, block_size) ||
        (epilogue != HIP_MATMUL_GROUP_EPI_CONCAT && !silu) ||
        (silu && (nseg != 2 || N[0] != N[1])))
        return hipErrorInvalidValue;
    hipStream_t stream = static_cast<hipStream_t>(stream_v);
    int8_t* a_qb = static_cast<int8_t*>(a_qb_scratch);
    float*  a_sc = static_cast<float*>(a_scale_scratch);

    const bool has_zp = zp_ptr && zp_ptr[0];
    Dp4aGroupArgsT<ZpT> g{};
    g.nseg = nseg;
    for (int s = 0; s < nseg; s++) {
        g.B[s]      = static_cast<const uint8_t*>(B[s]);
        g.scales[s] = static_cast<const __half*>(scales[s]);
        g.zp[s]     = has_zp ? static_cast<const ZpT*>(zp_ptr[s]) : nullptr;
        g.out[s]    = static_cast<__half*>(out[s]);
        g.N[s]      = N[s];
        if (N[s] < 1 || (has_zp && !g.zp[s]) || (!g.out[s] && (!silu || s == 0)))
            return hipErrorInvalidValue;
    }

    (void)hipGetLastError();
    if (quantize_a)
        launchDp4aQuantAct(stream, static_cast<const __half*>(A), a_qb, a_sc,
                           M, K, block_size);
    if (silu)
        launchDp4aGroupRows<true, ZpT>(stream, a_qb, a_sc, g,
                                       static_cast<int>(M), K, block_size);
    else
        launchDp4aGroupRows<false, ZpT>(stream, a_qb, a_sc, g,
                                        static_cast<int>(M), K, block_size);
    return hipGetLastError();
}

extern "C" int hip_matmul_nbits_dp4a_group_rows(
    void* stream_v, const void* A, int64_t M, int nseg, const void* const* B,
    const void* const* scales, const void* const* zp_u8, void* const* out,
    const int64_t* N, int64_t K, int64_t block_size, int epilogue,
    int quantize_a, void* a_qb_scratch, void* a_scale_scratch)
{
    return matmulNbitsDp4aGroupRowsImpl<uint8_t>(
        stream_v, A, M, nseg, B, scales, zp_u8, out, N, K, block_size, epilogue,
        quantize_a, a_qb_scratch, a_scale_scratch);
}

extern "C" int hip_matmul_nbits_dp4a_group_rows_f16zp(
    void* stream_v, const void* A, int64_t M, int nseg, const void* const* B,
    const void* const* scales, const void* const* zp_fp16, void* const* out,
    const int64_t* N, int64_t K, int64_t block_size, int epilogue,
    int quantize_a, void* a_qb_scratch, void* a_scale_scratch)
{
    if (!zp_fp16 || !zp_fp16[0])
        return matmulNbitsDp4aGroupRowsImpl<uint8_t>(
            stream_v, A, M, nseg, B, scales, nullptr, out, N, K, block_size,
            epilogue, quantize_a, a_qb_scratch, a_scale_scratch);
    return matmulNbitsDp4aGroupRowsImpl<__half>(
        stream_v, A, M, nseg, B, scales, zp_fp16, out, N, K, block_size,
        epilogue, quantize_a, a_qb_scratch, a_scale_scratch);
}

// `out` may alias `gate`: each element is read and written by one thread.
__global__ void matmul_nbits_silu_mul_kernel(const __half* gate,
                                             const __half* __restrict__ up,
                                             __half* out, int64_t n)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = groupSiluMul(static_cast<float>(gate[i]), static_cast<float>(up[i]));
}

extern "C" int hip_matmul_nbits_silu_mul(void* stream_v, const void* gate,
                                         const void* up, void* out, int64_t n)
{
    if (n <= 0) return hipSuccess;
    hipStream_t stream = static_cast<hipStream_t>(stream_v);
    (void)hipGetLastError();
    hipLaunchKernelGGL(matmul_nbits_silu_mul_kernel,
                       dim3(static_cast<unsigned>((n + 255) / 256)), dim3(256),
                       0, stream, static_cast<const __half*>(gate),
                       static_cast<const __half*>(up),
                       static_cast<__half*>(out), n);
    return hipGetLastError();
}

/* -----------------------------------------------------------------------
 * GEMV (int8) Autotune: dispatch, benchmark, cache
 *
 * Reuses kGemvConfigs (29 configs of BLOCK_SIZE x TILE_N) and the same
 * autotune mechanics as the int4 path, but launches the int8 GEMV kernel
 * matmul_nbits_gemv_kernel_i8 instead. A separate cache is used because
 * the int8 kernel's per-config performance ranking differs from int4 (B
 * is 2x larger at fp16-equivalent footprint, the inner loop has half as
 * many decode shifts, and zp is read directly as uint8 rather than
 * unpacked first).
 * ----------------------------------------------------------------------- */

static void launchGemvConfigI8(
    int config_id, hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const uint8_t* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs)
{
    auto& c = kGemvConfigs[config_id];
    dim3 grid(static_cast<unsigned>((N + c.tile_n - 1) / c.tile_n),
              static_cast<unsigned>(M),
              static_cast<unsigned>(batch));
    dim3 block(c.threads);

    // The (BS, TN) at every case ID below MUST match kGemvConfigs[ID].
    // grid/block above are computed from kGemvConfigs[config_id], while the
    // kernel template parameters BLOCK_SIZE/TILE_N are baked in here at
    // compile time. If the two ever drift, the launched grid/block won't
    // match the template the kernel was compiled for: cross-warp reduction
    // reads uninitialized warp_sums slots (NaN/Inf in output), the K
    // accumulation stride (BLOCK_SIZE) won't match the launched thread
    // count, and only a fraction of the N outputs get written -- the rest
    // keep whatever was in the (often reused) output buffer beforehand.
    // This kept layers.0 in_proj_a inheriting in_proj_b's residual values
    // and was masked for in_proj_b only because autotune's prior launches
    // happened to leave the slot in a "looks correct" state.
#define GEMV_I8_CASE(ID, BS, TN) \
    case ID: \
        hipLaunchKernelGGL( \
            HIP_KERNEL_NAME(matmul_nbits_gemv_kernel_i8<BS, TN>), \
            grid, block, 0, stream, A, B, sc, zp, bi, out, M, N, K, bs); \
        break

    switch (config_id) {
        GEMV_I8_CASE( 0,  32,  1);  GEMV_I8_CASE( 1,  32,  2);
        GEMV_I8_CASE( 2,  32,  4);  GEMV_I8_CASE( 3,  32,  8);
        GEMV_I8_CASE( 4,  64,  1);  GEMV_I8_CASE( 5,  64,  2);
        GEMV_I8_CASE( 6,  64,  4);  GEMV_I8_CASE( 7,  64,  8);
        GEMV_I8_CASE( 8,  64, 16);
        GEMV_I8_CASE( 9, 128,  1);  GEMV_I8_CASE(10, 128,  2);
        GEMV_I8_CASE(11, 128,  4);  GEMV_I8_CASE(12, 128,  8);
        GEMV_I8_CASE(13, 128, 16);
        GEMV_I8_CASE(14, 256,  1);  GEMV_I8_CASE(15, 256,  2);
        GEMV_I8_CASE(16, 256,  4);  GEMV_I8_CASE(17, 256,  8);
        GEMV_I8_CASE(18, 256, 16);
        GEMV_I8_CASE(19, 512,  1);  GEMV_I8_CASE(20, 512,  2);
        GEMV_I8_CASE(21, 512,  4);  GEMV_I8_CASE(22, 512,  8);
        GEMV_I8_CASE(23, 512, 16);
        GEMV_I8_CASE(24, 1024,  1); GEMV_I8_CASE(25, 1024,  2);
        GEMV_I8_CASE(26, 1024,  4); GEMV_I8_CASE(27, 1024,  8);
        GEMV_I8_CASE(28, 1024, 16);
        default: break;
    }
#undef GEMV_I8_CASE
}

static int tuneGemvConfigI8(
    hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const uint8_t* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs)
{
    float best_ms = 1e30f;
    int   best_id = 8; // 128 threads, TILE_N=8 -- safe default for typical N
    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0);
    hipEventCreate(&ev1);

    constexpr int WARMUP = 3;
    constexpr int ITERS  = 5;
    constexpr int kFloorIters = 15;  // extra iters for sub-0.1ms configs

    void* evict = gemvEvictAlloc();

    settleClock(ev0, ev1, stream, [&]{
        launchGemvConfigI8(best_id, stream, A, B, sc, zp, bi, out,
                           M, N, K, batch, bs);
    });

    for (int cid = 0; cid < kNumGemvConfigs; cid++) {
        float cfg_best_ms = timeConfigPeak(ev0, ev1, stream, WARMUP, ITERS,
                                            kFloorIters, 0.1f, evict, [&]{
            launchGemvConfigI8(cid, stream, A, B, sc, zp, bi, out,
                               M, N, K, batch, bs);
        });

        MATMUL_NBITS_AUTOTUNE_LOG(
            "[custom_kernels]   i8 config[%2d] threads=%3d tile_n=%d : %.4f ms\n",
            cid, kGemvConfigs[cid].threads, kGemvConfigs[cid].tile_n,
            cfg_best_ms);

        if (cfg_best_ms < best_ms) {
            best_ms = cfg_best_ms;
            best_id = cid;
        }
    }

    if (evict) (void)hipFree(evict);
    hipEventDestroy(ev0);
    hipEventDestroy(ev1);

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] GEMV-i8 autotune: M=%lld N=%lld K=%lld bs=%lld -> "
        "best config[%d] threads=%d tile_n=%d (%.4f ms/iter)\n",
        (long long)M, (long long)N, (long long)K, (long long)bs,
        best_id, kGemvConfigs[best_id].threads,
        kGemvConfigs[best_id].tile_n, best_ms);

    return best_id;
}

static std::unordered_map<std::string, int> gemv_i8_cache;
static std::mutex gemv_i8_tune_mutex;

static std::string gemvI8CacheKey(int64_t M, int64_t N, int64_t K,
                                   int64_t bs, bool has_zp) {
    // has_zp affects the inner loop (one global ZP read per iter), so
    // configs may rank differently with vs without -- key on it.
    return std::to_string(M) + "_" + std::to_string(N) + "_" +
           std::to_string(K) + "_" + std::to_string(bs) + "_" +
           (has_zp ? "1" : "0");
}

static int getOrTuneGemvConfigI8(
    hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const uint8_t* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs)
{
    const bool has_zp = (zp != nullptr);
    std::string key = gemvI8CacheKey(M, N, K, bs, has_zp);

    std::lock_guard<std::mutex> lock(gemv_i8_tune_mutex);

    auto it = gemv_i8_cache.find(key);
    if (it != gemv_i8_cache.end())
        return it->second;

    int best = tuneGemvConfigI8(stream, A, B, sc, zp, bi, out,
                                 M, N, K, batch, bs);
    gemv_i8_cache[key] = best;

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] GEMV-i8 cache: stored key=\"%s\" -> config[%d] "
        "(cache size=%zu)\n",
        key.c_str(), best, gemv_i8_cache.size());

    return best;
}

/* -----------------------------------------------------------------------
 * GEMV-M (int8) Autotune: config table, dispatch, benchmark, cache
 *
 * The int8 sibling of the GEMV-M section further down, and the reason it
 * exists: on a mixed int4/int8 checkpoint like Qwen3-8B int4-KLD, the int8 ops
 * carry roughly half the weight traffic -- every k/v projection, a third of the
 * attention and MLP projections, and the whole 622 MB lm_head -- and until now
 * none of it was M-blocked. A width-4 verify pass therefore streamed those
 * ~2.6 GB four times while the int4 half streamed its ~2.5 GB once.
 *
 * Same three parameters as the int4 table and the same reasoning about them
 * (threads * tile_n sets outstanding B loads, tile_m sets traffic, tile_n
 * amortises the A window), so the shapes are kept identical. The 1024-thread
 * row is dropped: int8 walks K in 16-byte steps, so K/16 <= 768 for every shape
 * in this model and a 1024-thread block leaves most of itself with no K work.
 * ----------------------------------------------------------------------- */

static constexpr GemvMConfig kGemvMI8Configs[] = {
    {  64,  8, 1}, {  64, 16, 1}, {  64,  2, 2}, {  64,  4, 2},
    {  64,  4, 4}, {  64,  8, 4}, {  64,  2, 8}, {  64,  4, 8},
    { 128,  8, 1}, { 128, 16, 1}, { 128,  2, 2}, { 128,  4, 2},
    { 128,  4, 4}, { 128,  8, 4}, { 128,  2, 8}, { 128,  4, 8},
    { 256,  8, 1}, { 256, 16, 1}, { 256,  2, 2}, { 256,  4, 2},
    { 256,  4, 4}, { 256,  8, 4}, { 256,  2, 8}, { 256,  4, 8},
    { 512,  8, 1}, { 512, 16, 1}, { 512,  2, 2}, { 512,  4, 2},
    { 512,  4, 4}, { 512,  8, 4}, { 512,  2, 8}, { 512,  4, 8},
    // Wide-tile_n M-blocked variants, appended so the ids above keep meaning
    // (the on-disk tune cache stores ids).
    {  64, 16, 4}, { 128, 16, 4}, { 256, 16, 4}, { 512, 16, 4},
    {  64,  8, 8}, { 128,  8, 8}, { 256,  8, 8}, { 512,  8, 8},
};
static constexpr int kNumGemvMI8Configs =
    static_cast<int>(sizeof(kGemvMI8Configs) / sizeof(kGemvMI8Configs[0]));

static void launchGemvMConfigI8(
    int config_id, hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const uint8_t* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs)
{
    auto& c = kGemvMI8Configs[config_id];
    dim3 grid(static_cast<unsigned>((N + c.tile_n - 1) / c.tile_n),
              static_cast<unsigned>((M + c.tile_m - 1) / c.tile_m),
              static_cast<unsigned>(batch));
    dim3 block(c.threads);

    // The (BS, TN, TM) at every case ID below MUST match kGemvMI8Configs[ID];
    // see the warning on launchGemvConfigI8 for what drift costs.
#define GEMV_MI8_CASE(ID, BS, TN, TM)                                          \
    case ID:                                                                   \
        hipLaunchKernelGGL(                                                    \
            HIP_KERNEL_NAME(matmul_nbits_gemv_kernel_i8<BS, TN, TM>),          \
            grid, block, 0, stream, A, B, sc, zp, bi, out, M, N, K, bs);       \
        break

#define GEMV_MI8_BLOCK(BASE, BS)                                               \
    GEMV_MI8_CASE(BASE + 0, BS,  8, 1); GEMV_MI8_CASE(BASE + 1, BS, 16, 1);    \
    GEMV_MI8_CASE(BASE + 2, BS,  2, 2); GEMV_MI8_CASE(BASE + 3, BS,  4, 2);    \
    GEMV_MI8_CASE(BASE + 4, BS,  4, 4); GEMV_MI8_CASE(BASE + 5, BS,  8, 4);    \
    GEMV_MI8_CASE(BASE + 6, BS,  2, 8); GEMV_MI8_CASE(BASE + 7, BS,  4, 8)

    switch (config_id) {
        GEMV_MI8_BLOCK( 0,   64);
        GEMV_MI8_BLOCK( 8,  128);
        GEMV_MI8_BLOCK(16,  256);
        GEMV_MI8_BLOCK(24,  512);
        GEMV_MI8_CASE(32,   64, 16, 4); GEMV_MI8_CASE(33,  128, 16, 4);
        GEMV_MI8_CASE(34,  256, 16, 4); GEMV_MI8_CASE(35,  512, 16, 4);
        GEMV_MI8_CASE(36,   64,  8, 8); GEMV_MI8_CASE(37,  128,  8, 8);
        GEMV_MI8_CASE(38,  256,  8, 8); GEMV_MI8_CASE(39,  512,  8, 8);
        default: break;
    }
#undef GEMV_MI8_BLOCK
#undef GEMV_MI8_CASE
}

static int tuneGemvMConfigI8(
    hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const uint8_t* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs)
{
    const GemvMCandidates cand =
        gemvMCandidates(kGemvMI8Configs, kNumGemvMI8Configs, M, N);
    // 512 threads, tile_n 8, tile_m 4: read-once default.
    int best_id = cand.heuristic >= 0 ? cand.heuristic : 29;
    if (cand.count == 0) return best_id;

    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0);
    hipEventCreate(&ev1);

    constexpr int WARMUP = 3;
    constexpr int ITERS  = 5;
    constexpr int kFloorIters = 15;  // extra iters for sub-0.1ms configs

    settleClock(ev0, ev1, stream, [&]{
        launchGemvMConfigI8(cand.ids[0], stream, A, B, sc, zp, bi, out,
                            M, N, K, batch, bs);
    });

    float best_ms = 1e30f;
    for (int i = 0; i < cand.count; i++) {
        const int cid = cand.ids[i];
        // nullptr evict: one traffic class, see gemvMCandidates.
        float cfg_best_ms = timeConfigPeak(ev0, ev1, stream, WARMUP, ITERS,
                                           kFloorIters, 0.1f, nullptr, [&]{
            launchGemvMConfigI8(cid, stream, A, B, sc, zp, bi, out,
                                M, N, K, batch, bs);
        });

        CUSTOM_KERNELS_DEBUG_LOG(
            "[custom_kernels]   i8 configM[%2d] threads=%3d tile_n=%d "
            "tile_m=%d : %.4f ms\n",
            cid, kGemvMI8Configs[cid].threads, kGemvMI8Configs[cid].tile_n,
            kGemvMI8Configs[cid].tile_m, cfg_best_ms);

        if (cfg_best_ms < best_ms) {
            best_ms = cfg_best_ms;
            best_id = cid;
        }
    }

    hipEventDestroy(ev0);
    hipEventDestroy(ev1);

    CUSTOM_KERNELS_DEBUG_LOG(
        "[custom_kernels] GEMV-M-i8 autotune: M=%lld N=%lld K=%lld bs=%lld -> "
        "best configM[%d] threads=%d tile_n=%d tile_m=%d (%.4f ms/iter, "
        "heuristic was configM[%d])\n",
        (long long)M, (long long)N, (long long)K, (long long)bs,
        best_id, kGemvMI8Configs[best_id].threads,
        kGemvMI8Configs[best_id].tile_n, kGemvMI8Configs[best_id].tile_m,
        best_ms, cand.heuristic);

    return best_id;
}

static std::unordered_map<std::string, int> gemv_m_i8_cache;
static std::mutex gemv_m_i8_tune_mutex;

// HIPDNN_EP_MATMUL_SMALLM_I8=0 falls back to the per-row int8 path. Separate
// from HIPDNN_EP_MATMUL_SMALLM so the int4 and int8 M-blocked paths can be
// attributed independently; both are on by default.
static bool gemvMBlockedEnabledI8() {
    static const bool enabled = [] {
#ifdef _WIN32
        char buf[8];
        unsigned long n = GetEnvironmentVariableA(
            "HIPDNN_EP_MATMUL_SMALLM_I8", buf, sizeof(buf));
        return !(n > 0 && buf[0] == '0');
#else
        const char* v = getenv("HIPDNN_EP_MATMUL_SMALLM_I8");
        return !(v && v[0] == '0');
#endif
    }();
    return enabled;
}

// HIPDNN_EP_MATMUL_SMALLM_I8_CFG=<id> pins the config, bypassing the autotune,
// so a candidate can be evaluated in a real forward pass rather than under the
// cache-warm conditions the tuner measures in.
static int gemvMI8ConfigOverride() {
    static const int cfg = [] {
#ifdef _WIN32
        char buf[16];
        unsigned long n = GetEnvironmentVariableA(
            "HIPDNN_EP_MATMUL_SMALLM_I8_CFG", buf, sizeof(buf));
        if (n == 0 || n >= sizeof(buf)) return -1;
        return atoi(buf);
#else
        const char* v = getenv("HIPDNN_EP_MATMUL_SMALLM_I8_CFG");
        return v ? atoi(v) : -1;
#endif
    }();
    return cfg;
}

static int getOrTuneGemvMConfigI8(
    hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const uint8_t* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs)
{
    const int forced = gemvMI8ConfigOverride();
    if (forced >= 0 && forced < kNumGemvMI8Configs)
        return forced;

    // Lookup mode answers from the heuristic and never sweeps; see
    // getOrTuneGemvMConfig for why this table cannot come from the offline LUT.
    if (matmulNbitsLutLookupEnabled()) {
        const GemvMCandidates cand =
            gemvMCandidates(kGemvMI8Configs, kNumGemvMI8Configs, M, N);
        return cand.heuristic >= 0 ? cand.heuristic : 29;
    }

    std::string key = std::to_string(M) + "_" + std::to_string(N) + "_" +
                      std::to_string(K) + "_" + std::to_string(bs) + "_" +
                      (zp != nullptr ? "1" : "0");

    std::lock_guard<std::mutex> lock(gemv_m_i8_tune_mutex);

    auto it = gemv_m_i8_cache.find(key);
    if (it != gemv_m_i8_cache.end())
        return it->second;

    int best = tuneGemvMConfigI8(stream, A, B, sc, zp, bi, out,
                                 M, N, K, batch, bs);
    gemv_m_i8_cache[key] = best;

    return best;
}

/* =======================================================================
 * Section 1c: Naive uint3 fallback kernel (row-major, any alignment, batched)
 *
 * Custom bits=3 packing (NOT part of the ONNX MatMulNBits nibble/byte
 * convention used by bits=4/8 above): weights are packed as a *continuous*
 * per-row 3-bit bitstream — value k occupies bits [3k, 3k+3) of row n's
 * bitstream, LSB-first. Row byte stride = ceil(K*3/8) bytes. This is the
 * natural bit-exact packing for a bit-width that doesn't divide 8 evenly,
 * and keeps B ~25% smaller than the uint4 layout (3/8 byte vs 4/8 byte per
 * weight) — the whole point of going below 4 bits is bandwidth, so we don't
 * waste a byte per weight the way the bits=8 path does.
 *
 * Zero points (if present) are plain uint8, one byte per group (NOT
 * bit-packed like bits=4's nibble zp) — 3-bit-packing the zp stream too
 * would only save a few dozen bytes total and isn't worth a dedicated
 * unpack kernel for this exploratory path. Default zp = 2^(bits-1) = 4.
 * ======================================================================= */

__global__ void matmul_nbits_kernel_u3(
    const __half* __restrict__ A,
    const uint8_t* __restrict__ B,
    const __half* __restrict__ scales,
    const uint8_t* __restrict__ zp,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int64_t M, int64_t N, int64_t K,
    int64_t block_size) {
  int64_t n = static_cast<int64_t>(blockIdx.x) * kBlockDim + threadIdx.x;
  int64_t m = static_cast<int64_t>(blockIdx.y) * kBlockDim + threadIdx.y;
  int64_t batch = blockIdx.z;

  if (m >= M || n >= N) return;

  int64_t k_blocks  = (K + block_size - 1) / block_size;
  int64_t row_bytes = (K * 3 + 7) / 8;

  float acc = 0.0f;
  const __half*  a_row = A + batch * M * K + m * K;
  const uint8_t* b_row = B + n * row_bytes;
  const __half*  s_row = scales + n * k_blocks;

  for (int64_t k = 0; k < K; k++) {
    int64_t grp = k / block_size;
    float scale_val = static_cast<float>(s_row[grp]);
    float zp_val = (zp != nullptr)
                       ? static_cast<float>(zp[n * k_blocks + grp])
                       : 4.0f;

    int64_t bit   = k * 3;
    int64_t byte0 = bit >> 3;
    int     shift = static_cast<int>(bit & 7);
    uint16_t combined = b_row[byte0];
    if (byte0 + 1 < row_bytes)
      combined |= static_cast<uint16_t>(b_row[byte0 + 1]) << 8;
    float qval = static_cast<float>((combined >> shift) & 0x7);

    acc += static_cast<float>(a_row[k]) * (qval - zp_val) * scale_val;
  }

  if (bias) {
    acc += static_cast<float>(bias[n]);
  }
  output[batch * M * N + m * N + n] = static_cast<__half>(acc);
}

/* =======================================================================
 * Section 1d: GEMV-style kernel for uint3 weights (autotuned, vectorized)
 *
 * Fast-path precondition: K % 32 == 0 AND block_size is a power of two
 * >= 32. block_size >= 32 matters because one scale/zp is read per 32-lane
 * chunk (grp = k32 >> bs_shift computed once for the whole chunk) — the
 * same implicit precondition the int4 GEMV kernel above has for its own
 * 32-nibble chunks. Smaller block_size falls back to the naive kernel.
 *
 * 32 elements = 96 bits = 12 bytes pack exactly into 3 x uint32 words,
 * loaded as one 96-bit `uint3` vector load per column. Every chunk's byte
 * offset (= chunk_idx * 12) is a multiple of 4, so the load is always
 * naturally aligned despite the "odd" 12-byte stride.
 *
 * Per-lane extraction: value i (0..31) occupies bits [3i, 3i+3) of the
 * 96-bit {w0,w1,w2} stream. Only lanes i=10 (straddles w0/w1) and i=21
 * (straddles w1/w2) cross a word boundary; every other lane is a single
 * shift+mask. The inner loop is fully unrolled over a compile-time index,
 * so the boundary-check branch folds away at compile time for the 30
 * non-crossing lanes.
 *
 * Reduction mirrors the int4 GEMV kernel's compile-time WARP_SIZE=32 path
 * (measured faster than a runtime __builtin_amdgcn_wavefrontsize() query
 * on RDNA3, per that kernel's notes).
 * ======================================================================= */

// __launch_bounds__: without it the compiler assumes a 1024-thread block and
// caps every instantiation at 128 VGPRs, whatever BLOCK_SIZE the launch uses.
// TILE_N = 16 needs a little more: 56 B/lane of scratch under ROCm 7.14, 68
// under 7.16 (u2: 0 -> 12).
template <int BLOCK_SIZE, int TILE_N>
__global__ __launch_bounds__(BLOCK_SIZE) void matmul_nbits_gemv_kernel_u3(
    const __half* __restrict__ A,
    const uint8_t* __restrict__ B,
    const __half* __restrict__ scales,
    const uint8_t* __restrict__ zp,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int64_t M, int64_t N, int64_t K,
    int64_t block_size)
{
    const int64_t n_base = static_cast<int64_t>(blockIdx.x) * TILE_N;
    const int64_t m      = blockIdx.y;
    const int64_t batch  = blockIdx.z;
    const int tid        = threadIdx.x;

    if (m >= M) return;

    const int64_t k_blocks  = (K + block_size - 1) / block_size;
    const int64_t row_bytes = (K * 3) / 8;  // K % 32 == 0 implies K % 8 == 0
    const int      bs_shift = __builtin_ctzll(
                                  static_cast<unsigned long long>(block_size));

    const __half* a_base = A + batch * M * K + m * K;

    const uint8_t* b_base_arr[TILE_N];
    const __half*  s_rows[TILE_N];
    int64_t        n_idx[TILE_N];
#pragma unroll
    for (int tn = 0; tn < TILE_N; tn++) {
        int64_t n  = n_base + tn;
        int64_t sn = (n < N) ? n : 0;
        n_idx[tn]  = sn;
        b_base_arr[tn] = B + sn * row_bytes;
        s_rows[tn] = scales + sn * k_blocks;
    }

    float partial[TILE_N];
#pragma unroll
    for (int tn = 0; tn < TILE_N; tn++)
        partial[tn] = 0.0f;

    const bool has_zp = (zp != nullptr);

    // ---- Phase 1: 32-lane (96-bit / uint3) vectorized main loop ----
    const int num_chunks = static_cast<int>(K / 32);
    for (int idx = tid; idx < num_chunks; idx += BLOCK_SIZE) {
        const int k32 = idx * 32;

        float a_vals[32];
        float a_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; i++) {
            a_vals[i] = static_cast<float>(a_base[k32 + i]);
            a_sum += a_vals[i];
        }

        const int grp = k32 >> bs_shift;

        uint3 b_pk[TILE_N];
        float sv[TILE_N];
#pragma unroll
        for (int tn = 0; tn < TILE_N; tn++) {
            b_pk[tn] = *reinterpret_cast<const uint3*>(
                            &b_base_arr[tn][idx * 12]);
            sv[tn]   = static_cast<float>(s_rows[tn][grp]);
        }
        // The zero points load next to B and the scales, all under one
        // uniform branch, so their latency hides behind the dot products.
        // Tested per column after each dot product, every column got its own
        // branch holding one load and a full wait, and ROCm 7.16 turns each
        // of those branches into more scalar code than 7.14 did.
        float zv[TILE_N];
        if (has_zp) {
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++)
                zv[tn] = static_cast<float>(zp[n_idx[tn] * k_blocks + grp]);
        } else {
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++)
                zv[tn] = 4.0f;  // 2^(bits-1)
        }

#pragma unroll
        for (int tn = 0; tn < TILE_N; tn++) {
            const uint32_t w0 = b_pk[tn].x, w1 = b_pk[tn].y, w2 = b_pk[tn].z;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; i++) {
                const int bit     = i * 3;
                const int wordIdx = bit >> 5;
                const int bitOff  = bit & 31;
                uint32_t lo = (wordIdx == 0) ? w0 : (wordIdx == 1) ? w1 : w2;
                uint32_t qv = (lo >> bitOff) & 0x7u;
                if (bitOff > 29) {
                    uint32_t hi = (wordIdx == 0) ? w1 : w2;
                    const int lowBits = 32 - bitOff;
                    qv |= (hi & ((1u << (3 - lowBits)) - 1u)) << lowBits;
                }
                dot = __fmaf_rn(a_vals[i], static_cast<float>(qv), dot);
            }
            partial[tn] += (dot - a_sum * zv[tn]) * sv[tn];
        }
    }

    // ---- Phase 2: scalar tail (K % 32 remainder) ----
    {
        const int k_tail = num_chunks * 32;
        for (int k = k_tail + tid; k < static_cast<int>(K); k += BLOCK_SIZE) {
            const float   a_val = static_cast<float>(a_base[k]);
            const int     grp   = k >> bs_shift;
            const int64_t bit   = static_cast<int64_t>(k) * 3;
            const int64_t byte0 = bit >> 3;
            const int     shift = static_cast<int>(bit & 7);

#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++) {
                float sv = static_cast<float>(s_rows[tn][grp]);
                float zv = has_zp
                              ? static_cast<float>(zp[n_idx[tn] * k_blocks + grp])
                              : 4.0f;
                uint16_t combined = b_base_arr[tn][byte0];
                if (byte0 + 1 < row_bytes)
                    combined |= static_cast<uint16_t>(b_base_arr[tn][byte0 + 1]) << 8;
                float qval = static_cast<float>((combined >> shift) & 0x7);
                partial[tn] += a_val * (qval - zv) * sv;
            }
        }
    }

    // --- Reduction: warp shuffle then shared memory (mirrors int4 path) ---
    // Compile-time wavefront size (32 on RDNA, 64 on CDNA/MI350). For a block
    // smaller than a hardware wave (e.g. BLOCK_SIZE=32 on wave64) only the first
    // BLOCK_SIZE lanes are live, so the single-wave shuffle tree below must start
    // at BLOCK_SIZE/2 -- starting at WARP_SIZE/2 would fold in inactive lanes.
    constexpr int WARP_SIZE = HIPDNN_WAVE_SIZE;
    const int warp_id   = tid / WARP_SIZE;
    const int lane_id   = tid % WARP_SIZE;
    constexpr int NUM_WARPS = (BLOCK_SIZE + WARP_SIZE - 1) / WARP_SIZE;
    constexpr int RED_W = BLOCK_SIZE < WARP_SIZE ? BLOCK_SIZE : WARP_SIZE;

#pragma unroll
    for (int tn = 0; tn < TILE_N; tn++) {
        for (int offset = RED_W >> 1; offset > 0; offset >>= 1)
            partial[tn] += __shfl_down(partial[tn], offset);
    }

    if constexpr (BLOCK_SIZE <= WARP_SIZE) {
        if (lane_id == 0) {
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++) {
                int64_t n = n_base + tn;
                if (n < N) {
                    float val = partial[tn];
                    if (bias)
                        val += static_cast<float>(bias[n]);
                    output[batch * M * N + m * N + n] =
                        static_cast<__half>(val);
                }
            }
        }
    } else {
        __shared__ float warp_sums[TILE_N * NUM_WARPS];

        if (lane_id == 0) {
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++)
                warp_sums[tn * NUM_WARPS + warp_id] = partial[tn];
        }
        __syncthreads();

        if (warp_id == 0) {
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++) {
                float val = (lane_id < NUM_WARPS)
                                ? warp_sums[tn * NUM_WARPS + lane_id] : 0.0f;
                for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1)
                    val += __shfl_down(val, offset);

                if (lane_id == 0) {
                    int64_t n = n_base + tn;
                    if (n < N) {
                        if (bias)
                            val += static_cast<float>(bias[n]);
                        output[batch * M * N + m * N + n] =
                            static_cast<__half>(val);
                    }
                }
            }
        }
    }
}

/* -----------------------------------------------------------------------
 * GEMV (uint3) Autotune: dispatch, benchmark, cache
 *
 * Reuses kGemvConfigs / GemvConfig from the int4 autotune above (same
 * (BLOCK_SIZE, TILE_N) search space), but launches matmul_nbits_gemv_kernel_u3
 * and caches into a dedicated map — the u3 kernel's per-config performance
 * ranking is unrelated to int4/int8 (different bytes/weight, different
 * unpack cost), so sharing a cache key space would silently reuse a
 * mistuned config.
 * ----------------------------------------------------------------------- */

static void launchGemvConfigU3(
    int config_id, hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const uint8_t* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs)
{
    auto& c = kGemvConfigs[config_id];
    dim3 grid(static_cast<unsigned>((N + c.tile_n - 1) / c.tile_n),
              static_cast<unsigned>(M),
              static_cast<unsigned>(batch));
    dim3 block(c.threads);

#define GEMV_U3_CASE(ID, BS, TN) \
    case ID: \
        hipLaunchKernelGGL( \
            HIP_KERNEL_NAME(matmul_nbits_gemv_kernel_u3<BS, TN>), \
            grid, block, 0, stream, A, B, sc, zp, bi, out, M, N, K, bs); \
        break

    switch (config_id) {
        GEMV_U3_CASE( 0,  32,  1);  GEMV_U3_CASE( 1,  32,  2);
        GEMV_U3_CASE( 2,  32,  4);  GEMV_U3_CASE( 3,  32,  8);
        GEMV_U3_CASE( 4,  64,  1);  GEMV_U3_CASE( 5,  64,  2);
        GEMV_U3_CASE( 6,  64,  4);  GEMV_U3_CASE( 7,  64,  8);
        GEMV_U3_CASE( 8,  64, 16);
        GEMV_U3_CASE( 9, 128,  1);  GEMV_U3_CASE(10, 128,  2);
        GEMV_U3_CASE(11, 128,  4);  GEMV_U3_CASE(12, 128,  8);
        GEMV_U3_CASE(13, 128, 16);
        GEMV_U3_CASE(14, 256,  1);  GEMV_U3_CASE(15, 256,  2);
        GEMV_U3_CASE(16, 256,  4);  GEMV_U3_CASE(17, 256,  8);
        GEMV_U3_CASE(18, 256, 16);
        GEMV_U3_CASE(19, 512,  1);  GEMV_U3_CASE(20, 512,  2);
        GEMV_U3_CASE(21, 512,  4);  GEMV_U3_CASE(22, 512,  8);
        GEMV_U3_CASE(23, 512, 16);
        GEMV_U3_CASE(24, 1024,  1); GEMV_U3_CASE(25, 1024,  2);
        GEMV_U3_CASE(26, 1024,  4); GEMV_U3_CASE(27, 1024,  8);
        GEMV_U3_CASE(28, 1024, 16);
        default: break;
    }
#undef GEMV_U3_CASE
}

static int tuneGemvConfigU3(
    hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const uint8_t* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs)
{
    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0);
    hipEventCreate(&ev1);

    float best_ms = 1e30f;
    int   best_id = 8;
    constexpr int WARMUP = 3;
    constexpr int ITERS  = 5;
    constexpr int kFloorIters = 15;  // extra iters for sub-0.1ms configs

    settleClock(ev0, ev1, stream, [&]{
        launchGemvConfigU3(best_id, stream, A, B, sc, zp, bi, out,
                           M, N, K, batch, bs);
    });

    for (int cid = 0; cid < kNumGemvConfigs; cid++) {
        float cfg_best_ms = timeConfigPeak(ev0, ev1, stream, WARMUP, ITERS,
                                            kFloorIters, 0.1f, nullptr, [&]{
            launchGemvConfigU3(cid, stream, A, B, sc, zp, bi, out,
                               M, N, K, batch, bs);
        });

        MATMUL_NBITS_AUTOTUNE_LOG(
            "[custom_kernels]   u3 config[%2d] threads=%3d tile_n=%d : %.4f ms\n",
            cid, kGemvConfigs[cid].threads, kGemvConfigs[cid].tile_n,
            cfg_best_ms);

        if (cfg_best_ms < best_ms) {
            best_ms = cfg_best_ms;
            best_id = cid;
        }
    }

    hipEventDestroy(ev0);
    hipEventDestroy(ev1);

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] GEMV-u3 autotune: M=%lld N=%lld K=%lld bs=%lld -> "
        "best config[%d] threads=%d tile_n=%d (%.4f ms/iter)\n",
        (long long)M, (long long)N, (long long)K, (long long)bs,
        best_id, kGemvConfigs[best_id].threads,
        kGemvConfigs[best_id].tile_n, best_ms);

    return best_id;
}

static std::unordered_map<std::string, int> gemv_u3_cache;
static std::mutex gemv_u3_tune_mutex;

static std::string gemvU3CacheKey(int64_t M, int64_t N, int64_t K,
                                  int64_t bs, bool has_zp) {
    return std::to_string(M) + "_" + std::to_string(N) + "_" +
           std::to_string(K) + "_" + std::to_string(bs) + "_" +
           (has_zp ? "1" : "0");
}

static int getOrTuneGemvConfigU3(
    hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const uint8_t* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs)
{
    const bool has_zp = (zp != nullptr);
    std::string key = gemvU3CacheKey(M, N, K, bs, has_zp);

    std::lock_guard<std::mutex> lock(gemv_u3_tune_mutex);

    auto it = gemv_u3_cache.find(key);
    if (it != gemv_u3_cache.end())
        return it->second;

    int best = tuneGemvConfigU3(stream, A, B, sc, zp, bi, out,
                                M, N, K, batch, bs);
    gemv_u3_cache[key] = best;

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] GEMV-u3 cache: stored key=\"%s\" -> config[%d] "
        "(cache size=%zu)\n",
        key.c_str(), best, gemv_u3_cache.size());

    return best;
}

/* =======================================================================
 * Section 1e: Naive uint2 fallback kernel (row-major, any alignment, batched)
 *
 * bits=2 packing: 4 values per byte, LSB-first (value k occupies bits
 * [2k, 2k+2) of row n's byte stream). Because 2 divides 8 evenly, this is
 * simultaneously the ONNX MatMulNBits blockwise convention (blob_size =
 * block_size*2/8 = block_size/4 bytes per block) AND a plain continuous
 * per-row bitstream -- when block_size % 4 == 0 the two layouts are
 * byte-identical, so no cross-byte straddling ever occurs (max shift 6 ->
 * value bits [6,8), always inside one byte). Row byte stride = ceil(K/4).
 *
 * Zero points (if present) are one value per group. ZPT selects the element
 * type: uint8_t for the ONNX packed-integer convention (default zp =
 * 2^(bits-1) = 2), or _Float16 for models that supply fractional FP16
 * zero-points (e.g. AMD Quark 2-bit with zp = 1.5). The dequant math is float
 * either way, so a fractional zp is handled with no change to the arithmetic.
 * ======================================================================= */

template <typename ZPT>
__global__ void matmul_nbits_kernel_u2(
    const __half* __restrict__ A,
    const uint8_t* __restrict__ B,
    const __half* __restrict__ scales,
    const ZPT* __restrict__ zp,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int64_t M, int64_t N, int64_t K,
    int64_t block_size) {
  int64_t n = static_cast<int64_t>(blockIdx.x) * kBlockDim + threadIdx.x;
  int64_t m = static_cast<int64_t>(blockIdx.y) * kBlockDim + threadIdx.y;
  int64_t batch = blockIdx.z;

  if (m >= M || n >= N) return;

  int64_t k_blocks  = (K + block_size - 1) / block_size;
  int64_t row_bytes = (K * 2 + 7) / 8;

  float acc = 0.0f;
  const __half*  a_row = A + batch * M * K + m * K;
  const uint8_t* b_row = B + n * row_bytes;
  const __half*  s_row = scales + n * k_blocks;

  for (int64_t k = 0; k < K; k++) {
    int64_t grp = k / block_size;
    float scale_val = static_cast<float>(s_row[grp]);
    float zp_val = (zp != nullptr)
                       ? static_cast<float>(zp[n * k_blocks + grp])
                       : 2.0f;

    int64_t bit   = k * 2;
    int64_t byte0 = bit >> 3;
    int     shift = static_cast<int>(bit & 7);
    // 2-bit value with shift in {0,2,4,6} never crosses a byte boundary.
    float qval = static_cast<float>((b_row[byte0] >> shift) & 0x3);

    acc += static_cast<float>(a_row[k]) * (qval - zp_val) * scale_val;
  }

  if (bias) {
    acc += static_cast<float>(bias[n]);
  }
  output[batch * M * N + m * N + n] = static_cast<__half>(acc);
}

/* =======================================================================
 * Section 1f: GEMV-style kernel for uint2 weights (autotuned, vectorized)
 *
 * Fast-path precondition: K % 32 == 0 AND block_size is a power of two
 * >= 32 (mirrors u3/u4). 32 elements = 64 bits = 8 bytes pack exactly into
 * 2 x uint32, loaded as one 64-bit `uint2` vector load per column. Every
 * chunk's byte offset (= chunk_idx * 8) is a multiple of 8, so the load is
 * always naturally aligned.
 *
 * Per-lane extraction: value i (0..31) occupies bits [2i, 2i+2) of the
 * 64-bit {w0,w1} stream. Because 2 divides 32 evenly, value 16 starts
 * exactly at bit 32 (the word boundary) -- NO value ever straddles two
 * words, so every lane is a single shift+mask (simpler than u3's uint3
 * loop, which had to special-case lanes 10 and 21).
 * ======================================================================= */

// See matmul_nbits_gemv_kernel_u3 for the __launch_bounds__.
template <int BLOCK_SIZE, int TILE_N, typename ZPT = uint8_t>
__global__ __launch_bounds__(BLOCK_SIZE) void matmul_nbits_gemv_kernel_u2(
    const __half* __restrict__ A,
    const uint8_t* __restrict__ B,
    const __half* __restrict__ scales,
    const ZPT* __restrict__ zp,
    const __half* __restrict__ bias,
    __half* __restrict__ output,
    int64_t M, int64_t N, int64_t K,
    int64_t block_size)
{
    const int64_t n_base = static_cast<int64_t>(blockIdx.x) * TILE_N;
    const int64_t m      = blockIdx.y;
    const int64_t batch  = blockIdx.z;
    const int tid        = threadIdx.x;

    if (m >= M) return;

    const int64_t k_blocks  = (K + block_size - 1) / block_size;
    const int64_t row_bytes = (K * 2) / 8;  // K % 32 == 0 implies K % 4 == 0
    const int      bs_shift = __builtin_ctzll(
                                  static_cast<unsigned long long>(block_size));

    const __half* a_base = A + batch * M * K + m * K;

    const uint8_t* b_base_arr[TILE_N];
    const __half*  s_rows[TILE_N];
    int64_t        n_idx[TILE_N];
#pragma unroll
    for (int tn = 0; tn < TILE_N; tn++) {
        int64_t n  = n_base + tn;
        int64_t sn = (n < N) ? n : 0;
        n_idx[tn]  = sn;
        b_base_arr[tn] = B + sn * row_bytes;
        s_rows[tn] = scales + sn * k_blocks;
    }

    float partial[TILE_N];
#pragma unroll
    for (int tn = 0; tn < TILE_N; tn++)
        partial[tn] = 0.0f;

    const bool has_zp = (zp != nullptr);

    // ---- Phase 1: 32-lane (64-bit / uint2) vectorized main loop ----
    const int num_chunks = static_cast<int>(K / 32);
    for (int idx = tid; idx < num_chunks; idx += BLOCK_SIZE) {
        const int k32 = idx * 32;

        float a_vals[32];
        float a_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; i++) {
            a_vals[i] = static_cast<float>(a_base[k32 + i]);
            a_sum += a_vals[i];
        }

        const int grp = k32 >> bs_shift;

        uint2 b_pk[TILE_N];
        float sv[TILE_N];
#pragma unroll
        for (int tn = 0; tn < TILE_N; tn++) {
            b_pk[tn] = *reinterpret_cast<const uint2*>(
                            &b_base_arr[tn][idx * 8]);
            sv[tn]   = static_cast<float>(s_rows[tn][grp]);
        }
        // See matmul_nbits_gemv_kernel_u3 for why the zero points load here.
        float zv[TILE_N];
        if (has_zp) {
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++)
                zv[tn] = static_cast<float>(zp[n_idx[tn] * k_blocks + grp]);
        } else {
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++)
                zv[tn] = 2.0f;  // 2^(bits-1)
        }

#pragma unroll
        for (int tn = 0; tn < TILE_N; tn++) {
            const uint32_t w0 = b_pk[tn].x, w1 = b_pk[tn].y;
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; i++) {
                const int bit     = i * 2;
                const int wordIdx = bit >> 5;
                const int bitOff  = bit & 31;
                uint32_t lo = (wordIdx == 0) ? w0 : w1;
                uint32_t qv = (lo >> bitOff) & 0x3u;
                dot = __fmaf_rn(a_vals[i], static_cast<float>(qv), dot);
            }
            partial[tn] += (dot - a_sum * zv[tn]) * sv[tn];
        }
    }

    // ---- Phase 2: scalar tail (K % 32 remainder) ----
    {
        const int k_tail = num_chunks * 32;
        for (int k = k_tail + tid; k < static_cast<int>(K); k += BLOCK_SIZE) {
            const float   a_val = static_cast<float>(a_base[k]);
            const int     grp   = k >> bs_shift;
            const int64_t bit   = static_cast<int64_t>(k) * 2;
            const int64_t byte0 = bit >> 3;
            const int     shift = static_cast<int>(bit & 7);

#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++) {
                float sv = static_cast<float>(s_rows[tn][grp]);
                float zv = has_zp
                              ? static_cast<float>(zp[n_idx[tn] * k_blocks + grp])
                              : 2.0f;
                float qval = static_cast<float>(
                                 (b_base_arr[tn][byte0] >> shift) & 0x3);
                partial[tn] += a_val * (qval - zv) * sv;
            }
        }
    }

    // --- Reduction: warp shuffle then shared memory (mirrors u3 path) ---
    // Compile-time wavefront size (32 on RDNA, 64 on CDNA/MI350). For a block
    // smaller than a hardware wave (e.g. BLOCK_SIZE=32 on wave64) only the first
    // BLOCK_SIZE lanes are live, so the single-wave shuffle tree below must start
    // at BLOCK_SIZE/2 -- starting at WARP_SIZE/2 would fold in inactive lanes.
    constexpr int WARP_SIZE = HIPDNN_WAVE_SIZE;
    const int warp_id   = tid / WARP_SIZE;
    const int lane_id   = tid % WARP_SIZE;
    constexpr int NUM_WARPS = (BLOCK_SIZE + WARP_SIZE - 1) / WARP_SIZE;
    constexpr int RED_W = BLOCK_SIZE < WARP_SIZE ? BLOCK_SIZE : WARP_SIZE;

#pragma unroll
    for (int tn = 0; tn < TILE_N; tn++) {
        for (int offset = RED_W >> 1; offset > 0; offset >>= 1)
            partial[tn] += __shfl_down(partial[tn], offset);
    }

    if constexpr (BLOCK_SIZE <= WARP_SIZE) {
        if (lane_id == 0) {
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++) {
                int64_t n = n_base + tn;
                if (n < N) {
                    float val = partial[tn];
                    if (bias)
                        val += static_cast<float>(bias[n]);
                    output[batch * M * N + m * N + n] =
                        static_cast<__half>(val);
                }
            }
        }
    } else {
        __shared__ float warp_sums[TILE_N * NUM_WARPS];

        if (lane_id == 0) {
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++)
                warp_sums[tn * NUM_WARPS + warp_id] = partial[tn];
        }
        __syncthreads();

        if (warp_id == 0) {
#pragma unroll
            for (int tn = 0; tn < TILE_N; tn++) {
                float val = (lane_id < NUM_WARPS)
                                ? warp_sums[tn * NUM_WARPS + lane_id] : 0.0f;
                for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1)
                    val += __shfl_down(val, offset);

                if (lane_id == 0) {
                    int64_t n = n_base + tn;
                    if (n < N) {
                        if (bias)
                            val += static_cast<float>(bias[n]);
                        output[batch * M * N + m * N + n] =
                            static_cast<__half>(val);
                    }
                }
            }
        }
    }
}

/* -----------------------------------------------------------------------
 * GEMV (uint2) Autotune: dispatch, benchmark, cache. Reuses kGemvConfigs
 * from the int4 autotune (same (BLOCK_SIZE, TILE_N) search space), caches
 * into a dedicated map -- the u2 decode cost differs from u3/u4.
 * ----------------------------------------------------------------------- */

template <typename ZPT = uint8_t>
static void launchGemvConfigU2(
    int config_id, hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const ZPT* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs)
{
    auto& c = kGemvConfigs[config_id];
    dim3 grid(static_cast<unsigned>((N + c.tile_n - 1) / c.tile_n),
              static_cast<unsigned>(M),
              static_cast<unsigned>(batch));
    dim3 block(c.threads);

#define GEMV_U2_CASE(ID, BS, TN) \
    case ID: \
        hipLaunchKernelGGL( \
            HIP_KERNEL_NAME(matmul_nbits_gemv_kernel_u2<BS, TN, ZPT>), \
            grid, block, 0, stream, A, B, sc, zp, bi, out, M, N, K, bs); \
        break

    switch (config_id) {
        GEMV_U2_CASE( 0,  32,  1);  GEMV_U2_CASE( 1,  32,  2);
        GEMV_U2_CASE( 2,  32,  4);  GEMV_U2_CASE( 3,  32,  8);
        GEMV_U2_CASE( 4,  64,  1);  GEMV_U2_CASE( 5,  64,  2);
        GEMV_U2_CASE( 6,  64,  4);  GEMV_U2_CASE( 7,  64,  8);
        GEMV_U2_CASE( 8,  64, 16);
        GEMV_U2_CASE( 9, 128,  1);  GEMV_U2_CASE(10, 128,  2);
        GEMV_U2_CASE(11, 128,  4);  GEMV_U2_CASE(12, 128,  8);
        GEMV_U2_CASE(13, 128, 16);
        GEMV_U2_CASE(14, 256,  1);  GEMV_U2_CASE(15, 256,  2);
        GEMV_U2_CASE(16, 256,  4);  GEMV_U2_CASE(17, 256,  8);
        GEMV_U2_CASE(18, 256, 16);
        GEMV_U2_CASE(19, 512,  1);  GEMV_U2_CASE(20, 512,  2);
        GEMV_U2_CASE(21, 512,  4);  GEMV_U2_CASE(22, 512,  8);
        GEMV_U2_CASE(23, 512, 16);
        GEMV_U2_CASE(24, 1024,  1); GEMV_U2_CASE(25, 1024,  2);
        GEMV_U2_CASE(26, 1024,  4); GEMV_U2_CASE(27, 1024,  8);
        GEMV_U2_CASE(28, 1024, 16);
        default: break;
    }
#undef GEMV_U2_CASE
}

template <typename ZPT = uint8_t>
static int tuneGemvConfigU2(
    hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const ZPT* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs)
{
    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0);
    hipEventCreate(&ev1);

    float best_ms = 1e30f;
    int   best_id = 8;
    constexpr int WARMUP = 3;
    constexpr int ITERS  = 5;
    constexpr int kFloorIters = 15;  // extra iters for sub-0.1ms configs

    settleClock(ev0, ev1, stream, [&]{
        launchGemvConfigU2(best_id, stream, A, B, sc, zp, bi, out,
                           M, N, K, batch, bs);
    });

    for (int cid = 0; cid < kNumGemvConfigs; cid++) {
        float cfg_best_ms = timeConfigPeak(ev0, ev1, stream, WARMUP, ITERS,
                                            kFloorIters, 0.1f, nullptr, [&]{
            launchGemvConfigU2(cid, stream, A, B, sc, zp, bi, out,
                               M, N, K, batch, bs);
        });

        MATMUL_NBITS_AUTOTUNE_LOG(
            "[custom_kernels]   u2 config[%2d] threads=%3d tile_n=%d : %.4f ms\n",
            cid, kGemvConfigs[cid].threads, kGemvConfigs[cid].tile_n,
            cfg_best_ms);

        if (cfg_best_ms < best_ms) {
            best_ms = cfg_best_ms;
            best_id = cid;
        }
    }

    hipEventDestroy(ev0);
    hipEventDestroy(ev1);

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] GEMV-u2 autotune: M=%lld N=%lld K=%lld bs=%lld -> "
        "best config[%d] threads=%d tile_n=%d (%.4f ms/iter)\n",
        (long long)M, (long long)N, (long long)K, (long long)bs,
        best_id, kGemvConfigs[best_id].threads,
        kGemvConfigs[best_id].tile_n, best_ms);

    return best_id;
}

static std::unordered_map<std::string, int> gemv_u2_cache;
static std::mutex gemv_u2_tune_mutex;

static std::string gemvU2CacheKey(int64_t M, int64_t N, int64_t K,
                                  int64_t bs, bool has_zp, bool zp_fp16) {
    return std::to_string(M) + "_" + std::to_string(N) + "_" +
           std::to_string(K) + "_" + std::to_string(bs) + "_" +
           (has_zp ? "1" : "0") + "_" + (zp_fp16 ? "f16" : "u8");
}

template <typename ZPT = uint8_t>
static int getOrTuneGemvConfigU2(
    hipStream_t stream,
    const __half* A, const uint8_t* B,
    const __half* sc, const ZPT* zp,
    const __half* bi, __half* out,
    int64_t M, int64_t N, int64_t K,
    int64_t batch, int64_t bs)
{
    const bool has_zp = (zp != nullptr);
    // fp16 (fractional) and uint8 (integer) zero-points compile to distinct
    // kernels with different perf, so they must not share a tuned config.
    std::string key = gemvU2CacheKey(M, N, K, bs, has_zp,
                                     !std::is_same<ZPT, uint8_t>::value);

    std::lock_guard<std::mutex> lock(gemv_u2_tune_mutex);

    auto it = gemv_u2_cache.find(key);
    if (it != gemv_u2_cache.end())
        return it->second;

    // The table has no batch dimension. Its B2 decode entries describe the
    // single-batch production route; retain online tuning for other batches.
    int best = batch == 1 ? matmulNbitsLutGemvConfig(
        matmul_lut::Phase::Decode, M, N, K, bs, has_zp, 2) : -1;
    if (best < 0)
        best = tuneGemvConfigU2<ZPT>(stream, A, B, sc, zp, bi, out,
                                   M, N, K, batch, bs);
    gemv_u2_cache[key] = best;

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] GEMV-u2 cache: stored key=\"%s\" -> config[%d] "
        "(cache size=%zu)\n",
        key.c_str(), best, gemv_u2_cache.size());

    return best;
}

/* =======================================================================
 * Section 2: RDNA3 WMMA Fused GEMM + Dequantization Kernel
 *
 * Computes C = A x dequant(B_packed)^T  where:
 *   A        : FP16 row-major (M x K), stride lda = K
 *   B_packed : uint4 packed into bytes (N x K/2), row-major per column
 *   scales   : FP16 (N x num_groups_k), per-column per-group scale
 *   zeros    : FP16 (N x num_groups_k), per-column per-group zero point
 *   C        : FP16 row-major (M x N), stride ldc = N
 *
 * Requires RDNA3+ (gfx11xx/gfx12xx) for WMMA intrinsics.
 * K must be multiple of 32. M and N can be any positive value (boundary-safe).
 * ======================================================================= */

/* =======================================================================
 * Section 2a: Standalone dequantization kernel (uint4 → fp16)
 *
 * For the separate dequant + fp16 GEMM path.
 * Each thread processes 8 nibbles (= 4 bytes) from one N row.
 * ======================================================================= */

__global__ void dequant_u4_to_fp16(
    const unsigned char* __restrict__ B_packed,
    const _Float16* __restrict__ scales,
    const _Float16* __restrict__ zeros,
    _Float16* __restrict__ B_fp16,
    int N, int K, int group_size, int num_groups_k)
{
    int n   = static_cast<int>(blockIdx.y);
    int k8  = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (n >= N || k8 >= K) return;

    int grp = k8 / group_size;
    _Float16 scale = scales[n * num_groups_k + grp];
    _Float16 zp    = zeros ? zeros[n * num_groups_k + grp] : (_Float16)8;

    // Row stride is num_groups_k * (group_size/2) bytes (ONNX MatMulNBits
    // padding: the last group is padded to a full group_size even when
    // K % group_size != 0), not a plain K/2 -- see GemmFp16U4Impl's
    // b_src_u4 comment. The intra-row offset (k8/2) is unaffected.
    uint32_t four = *reinterpret_cast<const uint32_t*>(
        &B_packed[n * (num_groups_k * (group_size / 2)) + k8 / 2]);

    _Float16 bv[8];
    bv[0] = (static_cast<_Float16>(static_cast<int>((four      ) & 0xF)) - zp) * scale;
    bv[1] = (static_cast<_Float16>(static_cast<int>((four >>  4) & 0xF)) - zp) * scale;
    bv[2] = (static_cast<_Float16>(static_cast<int>((four >>  8) & 0xF)) - zp) * scale;
    bv[3] = (static_cast<_Float16>(static_cast<int>((four >> 12) & 0xF)) - zp) * scale;
    bv[4] = (static_cast<_Float16>(static_cast<int>((four >> 16) & 0xF)) - zp) * scale;
    bv[5] = (static_cast<_Float16>(static_cast<int>((four >> 20) & 0xF)) - zp) * scale;
    bv[6] = (static_cast<_Float16>(static_cast<int>((four >> 24) & 0xF)) - zp) * scale;
    bv[7] = (static_cast<_Float16>(static_cast<int>((four >> 28)      )) - zp) * scale;

    _Float16* dst = &B_fp16[n * K + k8];
    *reinterpret_cast<uint2*>(dst)     = *reinterpret_cast<uint2*>(&bv[0]);
    *reinterpret_cast<uint2*>(dst + 4) = *reinterpret_cast<uint2*>(&bv[4]);
}

/* =======================================================================
 * Section 2b: WMMA kernel (supports both fused dequant and fp16 B)
 * ======================================================================= */

#include "matmul_nbits_wmma_core.h"
#include "matmul_nbits_wmma_core_x.h"

/* WMMA kernel entry points with per-variant GPU attributes */

#define GEMM_WG_SZ(BM, BN, WM, WN) \
    ((BM / (WM * 16)) * (BN / (WN * 16)) * 32)

template <int BM_T = 128, int BN_T = 128, int WT_M = 2, int WT_N = 2,
          int WAVES_EU = 8, bool BC = false,
          int BK_T = BM_T / (WT_M * WT_N)>
__global__
__attribute__((amdgpu_flat_work_group_size(
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N),
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N))))
__attribute__((amdgpu_waves_per_eu(WAVES_EU)))
void MatMulNBitsWMMA_NoZP(
    int M, int N, int K,
    const _Float16* __restrict__ A, int lda,
    const unsigned char* __restrict__ B_packed,
    const _Float16* __restrict__ scales,
    const _Float16* __restrict__ zeros,
    int group_size, int num_groups_k,
    _Float16* __restrict__ C, int ldc,
    int swizzle_n = 4, int b_row_bytes = 0)
{
    GemmFp16U4Impl<BM_T, BN_T, WT_M, WT_N, false, BC, true, BK_T>(
        M, N, K, A, lda, B_packed, scales, zeros,
        group_size, num_groups_k, C, ldc, swizzle_n, b_row_bytes);
}

template <int BM_T = 128, int BN_T = 128, int WT_M = 2, int WT_N = 2,
          int WAVES_EU = 8, bool BC = false,
          int BK_T = BM_T / (WT_M * WT_N)>
__global__
__attribute__((amdgpu_flat_work_group_size(
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N),
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N))))
__attribute__((amdgpu_waves_per_eu(WAVES_EU)))
void MatMulNBitsWMMA_ZP(
    int M, int N, int K,
    const _Float16* __restrict__ A, int lda,
    const unsigned char* __restrict__ B_packed,
    const _Float16* __restrict__ scales,
    const _Float16* __restrict__ zeros,
    int group_size, int num_groups_k,
    _Float16* __restrict__ C, int ldc,
    int swizzle_n = 4, int b_row_bytes = 0)
{
    GemmFp16U4Impl<BM_T, BN_T, WT_M, WT_N, true, BC, true, BK_T>(
        M, N, K, A, lda, B_packed, scales, zeros,
        group_size, num_groups_k, C, ldc, swizzle_n, b_row_bytes);
}

// MatMulNBits (int4, no zero points) fused with the HyperConnectionPreMix that
// reads its output as a feature gate; see HC_BRANCHES in
// matmul_nbits_wmma_core.h. One branch per warp-column tile, so WT_N branches.
// B is the weight already dequantized to fp16 [WT_N * hidden, K].
template <int BM_T, int BN_T, int WT_M, int WT_N, int WAVES_EU, int BK_T>
__global__
__attribute__((amdgpu_flat_work_group_size(
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N),
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N))))
__attribute__((amdgpu_waves_per_eu(WAVES_EU)))
void MatMulNBitsWMMA_HcPreMix(
    int M, int hidden, int K,
    const _Float16* __restrict__ A,
    const _Float16* __restrict__ B_fp16,
    const _Float16* __restrict__ streams,
    _Float16* __restrict__ C, float reduction_scale)
{
    // swizzle_n = 1 walks the grid row-major: all hidden/32 column blocks of
    // one 128-row A band run back to back while the whole fp16 B stays in L2.
    // The default 4-wide swizzle measured 9.5 vs 5.8 ms at M=18397, H=2560,
    // K=320 on gfx1151.
    GemmFp16U4Impl<BM_T, BN_T, WT_M, WT_N, false, true, false, BK_T, false,
                   false, false, false, false, 4, false, WT_N>(
        M, WT_N * hidden, K, A, K, B_fp16, nullptr, nullptr, 0, 0, C, hidden,
        /*swizzle_n=*/1, /*b_row_bytes=*/0, 0, 0, BM_T, nullptr, nullptr,
        streams, hidden, reduction_scale);
}

// GemmFp16U4ImplX entries. VARIANT packs the pipeline options of
// matmul_nbits_wmma_core_x.h in bits 0-6 (see WmmaConfig::variant); bit 7
// selects the CU-mode build of the same kernel.
#define WMMAX_VARIANT_ARGS(V) \
    ((V) & 1) ? 2 : 1, ((V) >> 1) & 1, ((V) >> 2) & 1, ((V) >> 3) & 3, \
    ((V) >> 5) & 1, ((V) >> 6) & 1
constexpr int kWmmaVariantCuMode = 128;

// CU mode is a per-kernel property (the descriptor's workgroup_processor_mode):
// the workgroup's waves share one CU and its half of the LDS instead of
// spreading over the WGP. It changes the kernel attributes only, so each
// entry point is defined once per mode from the same body. waves_per_eu is 1,
// as in the measurements: on gfx11 every value up to 6 allows 256 VGPRs.
#define MATMUL_NBITS_WMMAX_KERNEL(NAME, USE_ZEROS, MODE_ATTR)                    \
    template <int BM_T, int BN_T, int WT_M, int WT_N, bool BC, int BK_T,        \
              int VARIANT>                                                      \
    __global__ __attribute__((amdgpu_flat_work_group_size(                      \
        GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N), GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N)))) \
    __attribute__((amdgpu_waves_per_eu(1))) MODE_ATTR void NAME(               \
        int M, int N, int K, const _Float16* __restrict__ A, int lda,           \
        const unsigned char* __restrict__ B_packed,                             \
        const _Float16* __restrict__ scales, const _Float16* __restrict__ zeros, \
        int group_size, int num_groups_k, _Float16* __restrict__ C, int ldc,    \
        int swizzle_n, int b_row_bytes)                                         \
    {                                                                           \
        GemmFp16U4ImplX<BM_T, BN_T, WT_M, WT_N, USE_ZEROS, BC, BK_T,            \
                        WMMAX_VARIANT_ARGS(VARIANT)>(                           \
            M, N, K, A, lda, B_packed, scales, zeros, group_size, num_groups_k, \
            C, ldc, swizzle_n, b_row_bytes);                                    \
    }
// A device-code attribute: the host pass only sees the launch stub.
#if defined(__HIP_DEVICE_COMPILE__)
#define MATMUL_NBITS_CU_MODE __attribute__((target("cumode")))
#else
#define MATMUL_NBITS_CU_MODE
#endif
MATMUL_NBITS_WMMAX_KERNEL(MatMulNBitsWMMAX_NoZP, false, )
MATMUL_NBITS_WMMAX_KERNEL(MatMulNBitsWMMAX_ZP, true, )
MATMUL_NBITS_WMMAX_KERNEL(MatMulNBitsWMMAX_NoZP_CU, false, MATMUL_NBITS_CU_MODE)
MATMUL_NBITS_WMMAX_KERNEL(MatMulNBitsWMMAX_ZP_CU, true, MATMUL_NBITS_CU_MODE)
#undef MATMUL_NBITS_CU_MODE
#undef MATMUL_NBITS_WMMAX_KERNEL

// Specialized ragged-batch WMMA entry for QMoE prefill. Each z slice is one
// expert whose A/C rows begin at expert_row_offsets[e], while expert_counts
// supplies the number of valid rows.
//
// GemmFp16U4Impl requires A_VL = 2*BM/BN >= 1, so BN cannot exceed 2*BM.
// Wide-N / short-K therefore stays at 32x64. Long-K uses 64x64 (next legal
// tile: more threads, BK_T=64, fewer K-steps). BM=64 still early-exits every
// y-tile past count; extra rows are intra-block padding.
template <int BM_T, int BN_T>
__global__
__attribute__((amdgpu_flat_work_group_size(
    GEMM_WG_SZ(BM_T, BN_T, 1, 1),
    GEMM_WG_SZ(BM_T, BN_T, 1, 1))))
__attribute__((amdgpu_waves_per_eu(8)))
void MatMulNBitsWMMA_Grouped_NoZP(
    int N, int K,
    const _Float16* __restrict__ A,
    const unsigned char* __restrict__ B_packed,
    const _Float16* __restrict__ scales,
    const int32_t* __restrict__ expert_counts,
    const int32_t* __restrict__ expert_row_offsets,
    int group_size, int num_groups_k,
    _Float16* __restrict__ C)
{
    const int expert = static_cast<int>(blockIdx.z);
    const int count = expert_counts[expert];
    // The impl below runs with swizzle_n=1 so its row tile is exactly
    // blockIdx.y. Any other swizzle would remap the tile behind this test and
    // the surviving blocks would then compute the wrong rows.
    if (static_cast<int>(blockIdx.y) * BM_T >= count) return;

    // Rows are packed back-to-back across experts; a slice starts at its
    // routing prefix sum. BOUNDS_CHECK clamps every A read and C write to
    // `count`, so no tile-aligned padding is needed between slices.
    const size_t row0 = static_cast<size_t>(expert_row_offsets[expert]);
    const size_t b_stride = static_cast<size_t>(N) * (K >> 1);
    const size_t s_stride = static_cast<size_t>(N) * num_groups_k;

    GemmFp16U4Impl<BM_T, BN_T, 1, 1, false, true>(
        count, N, K,
        A + row0 * static_cast<size_t>(K), K,
        B_packed + static_cast<size_t>(expert) * b_stride,
        scales + static_cast<size_t>(expert) * s_stride,
        nullptr, group_size, num_groups_k,
        C + row0 * static_cast<size_t>(N), N,
        /*swizzle_n=*/1);
}

enum class GroupedWmmaGeometry {
  k32x64,
  k64x64,
};

// Returns a geometry the kernel can actually run for this shape, so callers
// switch on it without re-checking legality. 64x64 consumes a whole BK_T=64
// K-step and a full WMMA N tile, so it is only available when both divide;
// 32x64 (BK_T=32) covers everything the entry point already accepts. Within
// the legal set, 32x64 wins unless the average expert slice exceeds BM=32, or
// K is long relative to N (64x64: more threads, fewer K-steps).
static GroupedWmmaGeometry select_grouped_wmma_geometry(
    int64_t valid_rows, int64_t num_experts, int64_t N, int64_t K) {
  if ((K % 64) != 0 || (N % 64) != 0) return GroupedWmmaGeometry::k32x64;
  const int64_t avg_rows =
      num_experts > 0 ? (valid_rows + num_experts - 1) / num_experts : 0;
  if (avg_rows > 32 || (K >= 2048 && K >= 2 * N))
    return GroupedWmmaGeometry::k64x64;
  return GroupedWmmaGeometry::k32x64;
}

extern "C" int hip_matmul_nbits_grouped_wmma(
    void* stream,
    const void* A,
    const void* B,
    const void* scales,
    const void* expert_counts,
    const void* expert_row_offsets,
    void* output,
    int64_t max_m,
    int64_t valid_rows,
    int64_t num_experts,
    int64_t N,
    int64_t K,
    int64_t bits,
    int64_t block_size,
    int64_t element_size_bytes) {
  if (max_m <= 0 || num_experts <= 0 || N <= 0 || K <= 0) return 0;
  if (hipdnn_device_is_wave64()) {
    // WMMA is a wave32 instruction. Callers keep wave64 parts on the
    // per-expert host dispatch, so arriving here is a routing bug, not a
    // shape the entry point could have accepted.
    fprintf(stderr,
            "[custom_kernels] hip_matmul_nbits_grouped_wmma: requires wave32 "
            "(WMMA) hardware\n");
    return -1;
  }
  if (bits != 4 || element_size_bytes != 2 || (K % 32) != 0 ||
      block_size < 32 || (block_size % 32) != 0) {
    fprintf(stderr,
            "[custom_kernels] hip_matmul_nbits_grouped_wmma: unsupported "
            "geometry (max_m=%lld experts=%lld N=%lld K=%lld bits=%lld "
            "block=%lld elem=%lld)\n",
            (long long)max_m, (long long)num_experts, (long long)N,
            (long long)K, (long long)bits, (long long)block_size,
            (long long)element_size_bytes);
    return -1;
  }

  hipStream_t s = static_cast<hipStream_t>(stream);

#define GROUPED_WMMA_LAUNCH(BM_V, BN_V) do { \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V), \
               static_cast<unsigned>((max_m + BM_V - 1) / BM_V), \
               static_cast<unsigned>(num_experts)); \
    hipLaunchKernelGGL( \
        HIP_KERNEL_NAME(MatMulNBitsWMMA_Grouped_NoZP<BM_V, BN_V>), grid_, \
        dim3(GEMM_WG_SZ(BM_V, BN_V, 1, 1)), 0, s, \
        static_cast<int>(N), static_cast<int>(K), \
        static_cast<const _Float16*>(A), \
        static_cast<const unsigned char*>(B), \
        static_cast<const _Float16*>(scales), \
        static_cast<const int32_t*>(expert_counts), \
        static_cast<const int32_t*>(expert_row_offsets), \
        static_cast<int>(block_size), \
        static_cast<int>((K + block_size - 1) / block_size), \
        static_cast<_Float16*>(output)); \
} while(0)

  switch (select_grouped_wmma_geometry(valid_rows, num_experts, N, K)) {
    case GroupedWmmaGeometry::k64x64: GROUPED_WMMA_LAUNCH(64, 64); break;
    case GroupedWmmaGeometry::k32x64: GROUPED_WMMA_LAUNCH(32, 64); break;
  }

#undef GROUPED_WMMA_LAUNCH

  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr,
            "[custom_kernels] hip_matmul_nbits_grouped_wmma failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

/* -----------------------------------------------------------------------
 * Section 2b-smallm: direct-B WMMA for a few rows (MoE expert slices)
 *
 * WHY: GemmFp16U4Impl stages B through LDS one K-step at a time. Its smallest
 * tile (64x64, BK_T=16) moves 4 bytes of packed weight per thread per step and
 * then waits on a barrier, so a whole 90-workgroup gpt-oss expert GEMM keeps
 * only ~46 KB of weight in flight. Measured on gfx1151 (N=5760/2880, K=2880,
 * block 32, zp + bias, 128 distinct experts so nothing is cache-resident):
 * 237-330 us per expert (fc1+fc2) at M=4..64, i.e. 44-60 GB/s of weight, and
 * M barely matters because the cost is the weight stream. Batching experts
 * into one launch (MatMulNBitsWMMA_Grouped_NoZP) or spreading them over
 * streams did not change it; the per-step latency is inside the kernel.
 *
 * This kernel has no LDS staging and no K-loop barrier. Each wave owns a run
 * of CPW 32-wide K chunks; CPW is a template constant so every load and wait
 * is scheduled statically (a runtime-bounded ring measured ~20% slower). The
 * workgroup has ceil(nchunk / CPW) waves whose partial sums are reduced
 * through LDS once at the end. A lane loads its B column's packed nibbles
 * straight from global memory in WMMA fragment order (16 bytes per chunk)
 * with DB chunks in flight -- DB == CPW issues the wave's whole run up front
 * -- and dequantizes in registers with the same magic-bias fp16 math as
 * GemmFp16U4Impl, so B values are bit-identical. A comes from global/L2 with
 * DA chunks in flight. Same shapes: 108-112 us per expert at M=2..16
 * (~130 GB/s), 133-136 us at M=24..32, 179-194 us at M=48..64.
 *
 * Rows past M are loaded as zero and never stored. Requirements: K % 32 == 0,
 * power-of-two group_size >= 32, zero points packed uint4 (MatMulNBits
 * layout), fp16, or none (symmetric 8), wave32 WMMA, at most 16 waves
 * (K <= 16 * CPW * 32).
 * ----------------------------------------------------------------------- */

struct SmallMWmmaConfig {
    int tm, tn, cpw, db, da;
};

// tm x 16 rows and tn x 16 columns per workgroup, CPW chunks of 32 k per wave,
// DB / DA chunks of B / A in flight per wave. The first three are the defaults
// for M <= 16, M <= 32 and larger; configs 3 and 4 (CPW 10) and the last two
// (CPW 16) replace the first two at the K values listed in
// smallMWmmaDefaultConfig; config 5 is an alternative for sweeps.
static constexpr SmallMWmmaConfig kSmallMWmmaConfigs[] = {
    {1, 1, 18, 18, 2}, {2, 1, 18, 18, 1}, {4, 1, 10, 10, 1},
    {1, 1, 10, 10, 2}, {2, 1, 10, 10, 1}, {4, 1, 6, 6, 1},
    {1, 1, 16, 16, 2}, {2, 1, 16, 16, 1},
};
static constexpr int kNumSmallMWmmaConfigs =
    static_cast<int>(sizeof(kSmallMWmmaConfigs) / sizeof(kSmallMWmmaConfigs[0]));

// Eight packed nibbles (k..k+7 of one B column) -> four half2 words holding
// (q - zp) * s in k order. Same instruction sequence and rounding as the
// storeToShared dequant in GemmFp16U4Impl: bias_pk carries -(1024 + rint(zp))
// and zfrac_pk (rint(zp) - zp) * s, which is zero for an integer zp.
__device__ __forceinline__ void smallmDequant8(uint32_t packed, uint32_t bias_pk,
                                               uint32_t s_pk, uint32_t zfrac_pk,
                                               uint32_t* out) {
    constexpr uint32_t kMagicPk = 0x64006400u;
    const half2v bias2 = __builtin_bit_cast(half2v, bias_pk);
    const half2v scale2 = __builtin_bit_cast(half2v, s_pk);
    const half2v zfrac2 = __builtin_bit_cast(half2v, zfrac_pk);
    const uint32_t lo = packed & 0x0F0F0F0Fu;
    const uint32_t hi = (packed >> 4) & 0x0F0F0F0Fu;
    uint32_t raw[4];
    raw[0] = __builtin_amdgcn_perm(hi, lo, 0x0C040C00u);
    raw[1] = __builtin_amdgcn_perm(hi, lo, 0x0C050C01u);
    raw[2] = __builtin_amdgcn_perm(hi, lo, 0x0C060C02u);
    raw[3] = __builtin_amdgcn_perm(hi, lo, 0x0C070C03u);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const half2v q = __builtin_bit_cast(half2v, raw[i] | kMagicPk);
        out[i] = __builtin_bit_cast(uint32_t, __builtin_elementwise_fma(q + bias2, scale2, zfrac2));
    }
}

// One workgroup computes rows [row0, row0 + TM*16) x columns
// [col0, col0 + TN*16) of C = A * dequant(B)^T (+ bias). FULL means every wave
// owns exactly CPW chunks (nchunk % CPW == 0); otherwise the last wave's run
// is shorter and its loads are guarded. red is the dynamic LDS reduction
// buffer, [waves][TM*TN][8][32] floats. zp_mode: 0 none (symmetric 8),
// kSmallMZpFp16 fp16 [N][zp_stride], kSmallMZpU4 MatMulNBits packed nibbles
// [N][zp_stride bytes]; a 4-bit integer converts to fp16 exactly, so both give
// the same B values. GATHER reads A through a_row_ids: row m reads A row
// a_row_ids[m]. It is a template parameter because a runtime test around the
// id load made the compiler wait for all prologue loads before the A loads,
// slowing the kernels that do not gather.
constexpr int kSmallMZpFp16 = 1;
constexpr int kSmallMZpU4 = 2;

// Adds the wave's chunks [c0, c0 + cnt) (cnt <= CPW; FULL means cnt == CPW) to
// acc. Shared by the one-run-per-wave kernels and the dense kernel, whose
// waves walk a longer K range as several runs.
template <int TM, int TN, int CPW, int DB, int DA, bool FULL, bool GATHER = false>
__device__ __forceinline__ void SmallMWmmaAccum(
    float8 (&acc)[TM][TN], int c0, int cnt, int M, int N, int row0, int col0,
    const _Float16* __restrict__ A, int lda,
    const unsigned char* __restrict__ B, int b_row_bytes,
    const _Float16* __restrict__ scales,
    const void* __restrict__ zeros, int zp_mode, int zp_stride,
    int group_shift, int num_groups_k,
    const int32_t* __restrict__ a_row_ids = nullptr)
{
    // Fragment words: a gfx11 lane holds the whole 16-wide K step (8 dwords of
    // fp16), a gfx12-style lane half of it (4 dwords).
    constexpr int FRAG_U32 = HIPDNN_WMMA_FRAG_ELEMS / 2;

    const int lid  = threadIdx.x & 31;
    const int lane = lid & 15;
    const int k_off = hipdnn_wmma_k_off(lid >> 4);

    // Source A rows, before the scale loads: waiting for a load also waits
    // for every load issued before it, so ids loaded after the scales would
    // hold the A prefetch behind all of them.
    int a_src[TM];
#pragma unroll
    for (int tm = 0; tm < TM; tm++) {
        const int m = row0 + tm * 16 + lane;
        a_src[tm] = m < M ? (GATHER ? a_row_ids[m] : m) : 0;
    }

    // Scales and zero points for this wave's CPW chunks, loaded up front. The
    // zero-point mode is tested once around all of its loads: tested per chunk
    // (if (ok && zp_mode == ...) inside the j loop), the current compiler kept a uniform
    // branch per chunk and waited for each chunk's scale load inside it (one
    // s_waitcnt vmcnt(0) per chunk, 55 -> 79 waits at CPW=18), so the
    // prologue's loads ran one at a time: 3-8% on the gpt-oss expert layers.
    const unsigned char* b_col[TN];
    size_t ns[TN];
    int grp[CPW];
#pragma unroll
    for (int j = 0; j < CPW; j++)
        grp[j] = (FULL || j < cnt) ? (c0 + j) >> group_shift : 0;
    _Float16 rs[CPW][TN], rz[CPW][TN];
#pragma unroll
    for (int tn = 0; tn < TN; tn++) {
        const int n = col0 + tn * 16 + lane;
        ns[tn] = static_cast<size_t>(n < N ? n : 0);
        b_col[tn] = B + ns[tn] * b_row_bytes + c0 * 16;
        const _Float16* s_col = scales + ns[tn] * num_groups_k;
#pragma unroll
        for (int j = 0; j < CPW; j++) {
            const _Float16 s = s_col[grp[j]];
            rs[j][tn] = (FULL || j < cnt) ? s : (_Float16)0;
            rz[j][tn] = 8;
        }
    }
    if (zp_mode == kSmallMZpU4) {
#pragma unroll
        for (int tn = 0; tn < TN; tn++) {
            const uint8_t* z4 = static_cast<const uint8_t*>(zeros) + ns[tn] * zp_stride;
#pragma unroll
            for (int j = 0; j < CPW; j++) {
                const uint8_t b = z4[grp[j] >> 1];
                rz[j][tn] = static_cast<_Float16>((grp[j] & 1) ? (b >> 4) : (b & 0xF));
            }
        }
    } else if (zp_mode == kSmallMZpFp16) {
#pragma unroll
        for (int tn = 0; tn < TN; tn++) {
            const _Float16* z16 = static_cast<const _Float16*>(zeros) + ns[tn] * zp_stride;
#pragma unroll
            for (int j = 0; j < CPW; j++) rz[j][tn] = z16[grp[j]];
        }
    }
    const _Float16* a_row[TM];
    bool a_ok[TM];
#pragma unroll
    for (int tm = 0; tm < TM; tm++) {
        a_ok[tm] = row0 + tm * 16 + lane < M;
        a_row[tm] = A + static_cast<size_t>(a_src[tm]) * lda + c0 * 32 + k_off;
    }

    u32x4    rb[DB][TN];
    uint32_t ra[DA][TM][2][FRAG_U32];

    auto issueB = [&](int slot, int j) __attribute__((always_inline)) {
#pragma unroll
        for (int tn = 0; tn < TN; tn++) {
            u32x4 v = {0, 0, 0, 0};
            if (FULL || j < cnt) v = *reinterpret_cast<const u32x4*>(b_col[tn] + j * 16);
            rb[slot][tn] = v;
        }
    };
    auto issueA = [&](int slot, int j) __attribute__((always_inline)) {
#pragma unroll
        for (int tm = 0; tm < TM; tm++)
#pragma unroll
            for (int ks = 0; ks < 2; ks++)
#pragma unroll
                for (int w = 0; w < FRAG_U32; w += 4) {
                    u32x4 v = {0, 0, 0, 0};
                    if (a_ok[tm] && (FULL || j < cnt))
                        v = *reinterpret_cast<const u32x4*>(a_row[tm] + j * 32 + ks * 16 + w * 2);
                    ra[slot][tm][ks][w + 0] = v[0];
                    ra[slot][tm][ks][w + 1] = v[1];
                    ra[slot][tm][ks][w + 2] = v[2];
                    ra[slot][tm][ks][w + 3] = v[3];
                }
    };

    constexpr int PRO = DB > DA ? DB : DA;
#pragma unroll
    for (int j = 0; j < PRO && j < CPW; j++) {
        if (j < DB) issueB(j, j);
        if (j < DA) issueA(j, j);
    }

#pragma unroll
    for (int j = 0; j < CPW; j++) {
        const int sb = j % DB, sa = j % DA;
#pragma unroll
        for (int tn = 0; tn < TN; tn++) {
            // 1024 + zp is exact in fp16 only for an integer zp (the spacing
            // there is 1.0), so a fractional fp16 zp splits into the bias and
            // a small fma term; see smallmDequant8. Computed here rather than
            // kept per chunk so no extra array stays live across the K loop.
            const _Float16 zr = (_Float16)__builtin_rintf((float)rz[j][tn]);
            const _Float16 bias16 = -((_Float16)1024 + zr);
            const _Float16 zf16 = (zr - rz[j][tn]) * rs[j][tn];
            const uint16_t s_bits = __builtin_bit_cast(uint16_t, rs[j][tn]);
            const uint16_t b_bits = __builtin_bit_cast(uint16_t, bias16);
            const uint16_t f_bits = __builtin_bit_cast(uint16_t, zf16);
            const uint32_t s_pk = (uint32_t(s_bits) << 16) | s_bits;
            const uint32_t b_pk = (uint32_t(b_bits) << 16) | b_bits;
            const uint32_t f_pk = (uint32_t(f_bits) << 16) | f_bits;
#pragma unroll
            for (int ks = 0; ks < 2; ks++) {
                // Packed words covering this lane's k range of step ks.
                uint32_t bw[FRAG_U32];
#pragma unroll
                for (int w = 0; w < FRAG_U32 / 4; w++)
                    smallmDequant8(rb[sb][tn][(ks * 16 + k_off) / 8 + w], b_pk, s_pk, f_pk,
                                   &bw[w * 4]);
                half16 b_frag = __builtin_bit_cast(half16, bw);
#pragma unroll
                for (int tm = 0; tm < TM; tm++) {
                    half16 a_frag = __builtin_bit_cast(half16, ra[sa][tm][ks]);
                    acc[tm][tn] = HIPDNN_WMMA_F32_16X16X16_F16(a_frag, b_frag, acc[tm][tn]);
                }
            }
        }
        if (j + DB < CPW) issueB(sb, j + DB);
        if (j + DA < CPW) issueA(sa, j + DA);
    }
}

// Sums the waves' acc through red ([waves][TM*TN][8][32] floats) and writes
// rows [row0, row0 + TM*16) x columns [col0, col0 + TN*16) of C, plus bias.
template <int TM, int TN>
__device__ __forceinline__ void SmallMWmmaReduceStore(
    float* red, const float8 (&acc)[TM][TN], int M, int N, int row0, int col0,
    const _Float16* __restrict__ bias, _Float16* __restrict__ C, int ldc)
{
    constexpr int T = TM * TN;
    const int lid = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
#pragma unroll
    for (int t = 0; t < T; t++)
#pragma unroll
        for (int e = 0; e < 8; e++)
            red[((wid * T + t) * 8 + e) * 32 + lid] = acc[t / TN][t % TN][e];
    __syncthreads();

    const int waves = static_cast<int>(blockDim.x) >> 5;
    for (int idx = threadIdx.x; idx < T * 256; idx += blockDim.x) {
        const int l32 = idx & 31;
        const int e = (idx >> 5) & 7;
        const int t = idx >> 8;
        float v = 0.0f;
        for (int w = 0; w < waves; w++) v += red[((w * T + t) * 8 + e) * 32 + l32];
        const int row = row0 + (t / TN) * 16 + hipdnn_wmma_acc_row(l32 >> 4, e);
        const int col = col0 + (t % TN) * 16 + (l32 & 15);
        if (row < M && col < N) {
            if (bias) v += static_cast<float>(bias[col]);
            C[static_cast<size_t>(row) * ldc + col] = static_cast<_Float16>(v);
        }
    }
}

// One run of CPW chunks per wave: wave w owns chunks [w * CPW, w * CPW + CPW).
template <int TM, int TN, int CPW, int DB, int DA, bool FULL, bool GATHER = false>
__device__ __forceinline__ void SmallMWmmaImpl(
    float* red, int M, int N, int K, int row0, int col0,
    const _Float16* __restrict__ A, int lda,
    const unsigned char* __restrict__ B, int b_row_bytes,
    const _Float16* __restrict__ scales,
    const void* __restrict__ zeros, int zp_mode, int zp_stride,
    const _Float16* __restrict__ bias,
    int group_shift, int num_groups_k,
    _Float16* __restrict__ C, int ldc,
    const int32_t* __restrict__ a_row_ids = nullptr)
{
    const int c0 = static_cast<int>(threadIdx.x >> 5) * CPW;
    const int cnt = FULL ? CPW : min(CPW, (K >> 5) - c0);
    float8 acc[TM][TN];
#pragma unroll
    for (int tm = 0; tm < TM; tm++)
#pragma unroll
        for (int tn = 0; tn < TN; tn++)
#pragma unroll
            for (int e = 0; e < 8; e++) acc[tm][tn][e] = 0.0f;
    SmallMWmmaAccum<TM, TN, CPW, DB, DA, FULL, GATHER>(
        acc, c0, cnt, M, N, row0, col0, A, lda, B, b_row_bytes, scales, zeros,
        zp_mode, zp_stride, group_shift, num_groups_k, a_row_ids);
    SmallMWmmaReduceStore<TM, TN>(red, acc, M, N, row0, col0, bias, C, ldc);
}

// Ragged expert batch over a device-built row-tile list: blockIdx.y is a tile
// slot holding (expert, row0, rows) with rows <= TM*16, blockIdx.x the column
// tile. The expert's rows start at expert_row_offsets[expert] in C, and in A
// too unless GATHER: then grouped row r reads A row a_row_ids[r].
// B, scales, zeros and bias are expert-major. Slots at or past *num_row_tiles
// exit before touching memory, so grid.y only needs a host-side upper bound.
// Column-fastest order keeps concurrently running workgroups on contiguous
// weights of one expert; slot-fastest (every expert at once) measured 25-35%
// slower on real gpt-oss routing.
template <int TM, int TN, int CPW, int DB, int DA, bool FULL, bool GATHER>
__global__ __launch_bounds__(512)
void MatMulNBitsWMMA_SmallM_Grouped(
    int N, int K,
    const _Float16* __restrict__ A,
    const int32_t* __restrict__ a_row_ids,
    const unsigned char* __restrict__ B, int b_row_bytes,
    const _Float16* __restrict__ scales,
    const void* __restrict__ zeros, int zp_mode, int zp_stride,
    const _Float16* __restrict__ bias,
    const int32_t* __restrict__ expert_row_offsets,
    const int32_t* __restrict__ row_tiles,
    const int32_t* __restrict__ num_row_tiles,
    int group_shift, int num_groups_k,
    _Float16* __restrict__ C)
{
    extern __shared__ float smallm_red[];
    const int slot = static_cast<int>(blockIdx.y);
    if (slot >= *num_row_tiles) return;
    const int expert = row_tiles[3 * slot];
    const int row0 = row_tiles[3 * slot + 1];
    const int rows = row_tiles[3 * slot + 2];
    const size_t off = static_cast<size_t>(expert_row_offsets[expert]);
    const size_t e_rows = static_cast<size_t>(expert) * N;
    const size_t zp_elem = zp_mode == kSmallMZpFp16 ? sizeof(_Float16) : 1;
    SmallMWmmaImpl<TM, TN, CPW, DB, DA, FULL, GATHER>(
        smallm_red, row0 + rows, N, K, row0,
        static_cast<int>(blockIdx.x) * TN * 16, GATHER ? A : A + off * K, K,
        B + e_rows * b_row_bytes, b_row_bytes,
        scales + e_rows * num_groups_k,
        zp_mode ? static_cast<const char*>(zeros) + e_rows * zp_stride * zp_elem
                : nullptr,
        zp_mode, zp_stride, bias ? bias + e_rows : nullptr, group_shift,
        num_groups_k, C + off * N, N, GATHER ? a_row_ids + off : nullptr);
}

// Config chosen by tile height when the caller passes cfg < 0. Picked from a
// sweep on gfx1151 with the gpt-oss expert shapes (fc1 N=5760 / fc2 N=2880,
// K=2880, block 32). The CPW 16 variants are used only at the K values where
// they were measured faster than CPW 18 (gfx1151, grouped expert GEMMs at
// block 128, 16- and 32-row tiles: 9-14% at K=512, 1024, 2048 and 3072). At
// the Qwen3.8-Flash-Next expert shapes (block 32, 512 experts, top 10) CPW 16
// at K=2560 and CPW 10 at K=640 make a 512-token QMoE prefill 25% faster on
// gfx1151. Every other K keeps the CPW 18 default.
static int smallMWmmaDefaultConfig(int64_t M, int64_t K) {
    const bool cpw16 =
        K == 512 || K == 1024 || K == 2048 || K == 2560 || K == 3072;
    const bool cpw10 = K == 640;
    if (M <= 16) return cpw16 ? 6 : cpw10 ? 3 : 0;
    if (M <= 32) return cpw16 ? 7 : cpw10 ? 4 : 1;
    return 2;
}

// Launch geometry; false when the shape or config cannot run this kernel.
struct SmallMWmmaLaunch {
    SmallMWmmaConfig c;
    int waves, group_shift, ngk, b_row_bytes, zp_mode, zp_stride;
    bool full;
    size_t lds_bytes;
};

static bool smallMWmmaPlan(int cfg, int64_t N, int64_t K, int64_t bits,
                           int64_t block_size, int64_t element_size_bytes,
                           const void* zero_points, int zp_packed_u4,
                           SmallMWmmaLaunch* p) {
    if (hipdnn_device_is_wave64() || bits != 4 || element_size_bytes != 2 ||
        N <= 0 || K <= 0 || (K % 32) != 0 || block_size < 32 ||
        (block_size & (block_size - 1)) != 0)
        return false;
    if (cfg < 0 || cfg >= kNumSmallMWmmaConfigs) return false;
    p->c = kSmallMWmmaConfigs[cfg];
    const int nchunk = static_cast<int>(K / 32);
    p->waves = (nchunk + p->c.cpw - 1) / p->c.cpw;
    p->full = (nchunk % p->c.cpw) == 0;
    p->lds_bytes = static_cast<size_t>(p->waves) * p->c.tm * p->c.tn * 256 * sizeof(float);
    if (p->waves > 16 || p->lds_bytes > 64 * 1024) return false;
    p->group_shift = 0;
    while ((32LL << p->group_shift) < block_size) p->group_shift++;
    p->ngk = static_cast<int>((K + block_size - 1) / block_size);
    p->b_row_bytes = static_cast<int>((K + 1) / 2);
    p->zp_mode = !zero_points ? 0 : zp_packed_u4 ? kSmallMZpU4 : kSmallMZpFp16;
    p->zp_stride = zp_packed_u4 ? (p->ngk + 1) / 2 : p->ngk;
    return true;
}

extern "C" int hip_matmul_nbits_wmma_smallm_grouped_supported(
    int cfg, int64_t tile_rows, int64_t N, int64_t K, int64_t bits,
    int64_t block_size, int64_t element_size_bytes) {
  if (tile_rows <= 0) return 0;
  if (cfg < 0) cfg = smallMWmmaDefaultConfig(tile_rows, K);
  SmallMWmmaLaunch p;
  if (!smallMWmmaPlan(cfg, N, K, bits, block_size, element_size_bytes,
                      nullptr, 0, &p))
    return 0;
  return tile_rows <= p.c.tm * 16 ? 1 : 0;
}

#define SMALLM_WMMA_CASES(X)                                                  \
    X(0, 1, 1, 18, 18, 2) X(1, 2, 1, 18, 18, 1) X(2, 4, 1, 10, 10, 1)         \
    X(3, 1, 1, 10, 10, 2) X(4, 2, 1, 10, 10, 1) X(5, 4, 1, 6, 6, 1)          \
    X(6, 1, 1, 16, 16, 2) X(7, 2, 1, 16, 16, 1)

extern "C" int hip_matmul_nbits_wmma_smallm_grouped(
    void* stream, int cfg, const void* A, const void* a_row_ids,
    const void* B, const void* scales, const void* zero_points,
    int zp_packed_u4, const void* bias, const void* expert_row_offsets,
    const void* row_tiles, const void* num_row_tiles, void* output,
    int64_t max_row_tiles, int64_t tile_rows, int64_t N, int64_t K,
    int64_t bits, int64_t block_size, int64_t element_size_bytes) {
  if (max_row_tiles <= 0 || N <= 0 || K <= 0) return 0;
  if (tile_rows <= 0) return -1;
  if (cfg < 0) cfg = smallMWmmaDefaultConfig(tile_rows, K);
  SmallMWmmaLaunch p;
  if (!smallMWmmaPlan(cfg, N, K, bits, block_size, element_size_bytes,
                      zero_points, zp_packed_u4, &p))
    return -1;
  if (tile_rows > p.c.tm * 16) return -1;

  hipStream_t s = static_cast<hipStream_t>(stream);
  dim3 grid(static_cast<unsigned>((N + p.c.tn * 16 - 1) / (p.c.tn * 16)),
            static_cast<unsigned>(max_row_tiles));
  dim3 block(static_cast<unsigned>(p.waves * 32));

#define SMALLM_GROUPED_LAUNCH_ONE(TM, TN, CPW, DB, DA, FULL, GATHER)            \
  hipLaunchKernelGGL(                                                         \
      HIP_KERNEL_NAME(                                                        \
          MatMulNBitsWMMA_SmallM_Grouped<TM, TN, CPW, DB, DA, FULL, GATHER>), \
      grid, block, p.lds_bytes, s, static_cast<int>(N), static_cast<int>(K),  \
      static_cast<const _Float16*>(A),                                        \
      static_cast<const int32_t*>(a_row_ids),                                 \
      static_cast<const unsigned char*>(B), p.b_row_bytes,                    \
      static_cast<const _Float16*>(scales), zero_points, p.zp_mode,           \
      p.zp_stride, static_cast<const _Float16*>(bias),                        \
      static_cast<const int32_t*>(expert_row_offsets),                        \
      static_cast<const int32_t*>(row_tiles),                                 \
      static_cast<const int32_t*>(num_row_tiles), p.group_shift, p.ngk,       \
      static_cast<_Float16*>(output))
#define SMALLM_GROUPED_LAUNCH(ID, TM, TN, CPW, DB, DA)                         \
  case ID:                                                                    \
    if (p.full && a_row_ids)                                                  \
      SMALLM_GROUPED_LAUNCH_ONE(TM, TN, CPW, DB, DA, true, true);             \
    else if (p.full)                                                          \
      SMALLM_GROUPED_LAUNCH_ONE(TM, TN, CPW, DB, DA, true, false);            \
    else if (a_row_ids)                                                       \
      SMALLM_GROUPED_LAUNCH_ONE(TM, TN, CPW, DB, DA, false, true);            \
    else                                                                      \
      SMALLM_GROUPED_LAUNCH_ONE(TM, TN, CPW, DB, DA, false, false);           \
    break;
  (void)hipGetLastError();
  switch (cfg) { SMALLM_WMMA_CASES(SMALLM_GROUPED_LAUNCH) }
#undef SMALLM_GROUPED_LAUNCH
#undef SMALLM_GROUPED_LAUNCH_ONE

  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr,
            "[custom_kernels] hip_matmul_nbits_wmma_smallm_grouped failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

#undef SMALLM_WMMA_CASES

/* -----------------------------------------------------------------------
 * Section 2b-smallm-dense: the direct-B WMMA core for a dense MatMulNBits of
 * a few rows (8..16 by default: a block drafter's block, a wide verify call).
 *
 * The LDS-staged WMMA tiles this M range otherwise takes stream the weight at
 * a fraction of the bus: their smallest tiles compute 32-64 rows whatever M
 * is, keep little weight in flight per workgroup and wait on a barrier every
 * K step. Here every row tile reads the weight once, straight into registers,
 * as in the expert kernel above. What differs is K: a wave owns a contiguous
 * range of `per` chunks and walks it as runs of CPW, so a long K (a down
 * projection, or the context projection of a drafter) keeps at most 16 waves
 * per workgroup instead of needing one wave per CPW chunks. Rows start at
 * blockIdx.y * TM * 16; rows past M read zero and are not stored.
 *
 * B rows are num_groups_k * (group_size / 2) bytes apart, which is K / 2 only
 * when group_size divides K.
 * ----------------------------------------------------------------------- */
template <int TM, int TN, int CPW, int DB, int DA, bool FULL>
__global__ __launch_bounds__(512)
void MatMulNBitsWMMA_SmallM_Dense(
    int M, int N, int K, int per,
    const _Float16* __restrict__ A,
    const unsigned char* __restrict__ B, int b_row_bytes,
    const _Float16* __restrict__ scales,
    const void* __restrict__ zeros, int zp_mode, int zp_stride,
    const _Float16* __restrict__ bias,
    int group_shift, int num_groups_k,
    _Float16* __restrict__ C)
{
    extern __shared__ float smallm_red[];
    const int row0 = static_cast<int>(blockIdx.y) * TM * 16;
    const int col0 = static_cast<int>(blockIdx.x) * TN * 16;
    const int nchunk = K >> 5;
    const int begin = static_cast<int>(threadIdx.x >> 5) * per;
    const int end = min(nchunk, begin + per);
    float8 acc[TM][TN];
#pragma unroll
    for (int tm = 0; tm < TM; tm++)
#pragma unroll
        for (int tn = 0; tn < TN; tn++)
#pragma unroll
            for (int e = 0; e < 8; e++) acc[tm][tn][e] = 0.0f;
    for (int c0 = begin; c0 < end; c0 += CPW)
        SmallMWmmaAccum<TM, TN, CPW, DB, DA, FULL>(
            acc, c0, FULL ? CPW : min(CPW, end - c0), M, N, row0, col0, A, K,
            B, b_row_bytes, scales, zeros, zp_mode, zp_stride, group_shift,
            num_groups_k);
    SmallMWmmaReduceStore<TM, TN>(smallm_red, acc, M, N, row0, col0, bias, C, N);
}

// (id, TM, TN, CPW, DB, DA). Register use grows with DB * TN (weight words in
// flight) and DA * TM (activation words), so the wider tiles carry fewer
// chunks in flight to stay spill-free under the 1024-VGPR budget of
// gfx11-generic.
#define SMALLM_DENSE_CASES(X)                                                 \
    X(0, 1, 1, 8, 8, 2) X(1, 1, 2, 8, 8, 2) X(2, 1, 2, 12, 12, 2)             \
    X(3, 1, 1, 6, 6, 2) X(4, 1, 1, 10, 10, 2) X(5, 1, 1, 18, 18, 2)           \
    X(6, 2, 2, 8, 8, 1) X(7, 2, 1, 8, 8, 1) X(8, 2, 1, 18, 18, 1)

static constexpr SmallMWmmaConfig kSmallMDenseConfigs[] = {
#define SMALLM_DENSE_ENTRY(ID, TM, TN, CPW, DB, DA) {TM, TN, CPW, DB, DA},
    SMALLM_DENSE_CASES(SMALLM_DENSE_ENTRY)
#undef SMALLM_DENSE_ENTRY
};
static constexpr int kNumSmallMDenseConfigs = static_cast<int>(
    sizeof(kSmallMDenseConfigs) / sizeof(kSmallMDenseConfigs[0]));

// HIPDNN_EP_MATMUL_WMMA_SMALLM=0 keeps these rows on the paths they took
// before (the A/B control); _MIN_M / _MAX_M move the row window; _CFG pins an
// entry of kSmallMDenseConfigs; _WAVES caps the waves per workgroup.
//
// The default window is the rows of one 16-row tile, where every row tile
// reads the weight once and no rows are computed in vain. With two row tiles
// (17..32) the weight is read twice, and the 64-row LDS tile, which reads it
// once, is faster on some shapes, so those rows stay opt-in. Rows the dp4a
// kernels take (HIPDNN_EP_MATMUL_DP4A_MAX_M) stay on them: at a few rows they
// are faster, and a group of projections shares one activation quantization.
static bool smallMDenseEnabled() {
    static const bool on = dp4aEnvInt("HIPDNN_EP_MATMUL_WMMA_SMALLM", 1) != 0;
    return on;
}
static int smallMDenseMinM() {
    static const int v = [] {
        const int m = dp4aEnvInt("HIPDNN_EP_MATMUL_WMMA_SMALLM_MIN_M", 8);
        return m < 2 ? 2 : m;
    }();
    return v;
}
static int smallMDenseMaxM() {
    static const int v = [] {
        const int m = dp4aEnvInt("HIPDNN_EP_MATMUL_WMMA_SMALLM_MAX_M", 16);
        return m > 64 ? 64 : m;
    }();
    return v;
}
static int smallMDenseForcedConfig() {
    static const int v = [] {
        const int c = dp4aEnvInt("HIPDNN_EP_MATMUL_WMMA_SMALLM_CFG", -1);
        return c >= 0 && c < kNumSmallMDenseConfigs ? c : -1;
    }();
    return v;
}
static int smallMDenseMaxWaves() {
    static const int v = [] {
        const int w = dp4aEnvInt("HIPDNN_EP_MATMUL_WMMA_SMALLM_WAVES", 16);
        return w < 1 ? 1 : (w > 16 ? 16 : w);
    }();
    return v;
}

// From the sweep above. One row tile: a K long enough for several runs per
// wave favours two column tiles with more chunks in flight; a very wide N two
// column tiles, which halves how often the rows are re-read from L2.
static int smallMDenseDefaultConfig(int64_t M, int64_t N, int64_t K) {
    if (M <= 16) {
        if (K >= 16384) return 2;
        if (N >= 65536) return 1;
        return 0;
    }
    return K <= 4096 ? 7 : 6;
}

struct SmallMDenseLaunch {
    SmallMWmmaConfig c;
    int waves, per, group_shift, ngk, b_row_bytes, zp_stride;
    bool full;
    size_t lds_bytes;
};

static bool smallMDensePlan(int cfg, int64_t M, int64_t N, int64_t K,
                            int64_t block_size, int zp_packed_u4,
                            SmallMDenseLaunch* p) {
    if (hipdnn_device_is_wave64() || M <= 0 || N <= 0 || K <= 0 ||
        (K % 32) != 0 || K > INT32_MAX || N > INT32_MAX || M > INT32_MAX ||
        block_size < 32 || block_size > (1LL << 30) ||
        (block_size & (block_size - 1)) != 0)
        return false;
    const int64_t ngk = (K + block_size - 1) / block_size;
    if (ngk * (block_size / 2) > INT32_MAX) return false;
    if (cfg < 0 || cfg >= kNumSmallMDenseConfigs) return false;
    p->c = kSmallMDenseConfigs[cfg];
    const int64_t nchunk = K / 32;
    const int64_t tile = static_cast<int64_t>(p->c.tm) * p->c.tn;
    int64_t waves = (nchunk + p->c.cpw - 1) / p->c.cpw;
    waves = std::min<int64_t>(waves, smallMDenseMaxWaves());
    waves = std::min<int64_t>(waves, (64 * 1024) / (tile * 256 * sizeof(float)));
    if (waves < 1) return false;
    // Whole runs per wave, so only the last wave can end on a partial run.
    int64_t per = (nchunk + waves - 1) / waves;
    per = (per + p->c.cpw - 1) / p->c.cpw * p->c.cpw;
    p->per = static_cast<int>(per);
    p->waves = static_cast<int>((nchunk + per - 1) / per);
    // Runs start at multiples of CPW, so every run is whole when CPW divides
    // the chunk count.
    p->full = (nchunk % p->c.cpw) == 0;
    p->lds_bytes = static_cast<size_t>(p->waves) * tile * 256 * sizeof(float);
    p->group_shift = 0;
    while ((32LL << p->group_shift) < block_size) p->group_shift++;
    p->ngk = static_cast<int>(ngk);
    p->b_row_bytes = static_cast<int>(ngk * (block_size / 2));
    p->zp_stride = zp_packed_u4 ? (p->ngk + 1) / 2 : p->ngk;
    return true;
}

static int forcedWmmaConfig();

extern "C" int hip_matmul_nbits_wmma_smallm_config_count() {
    return kNumSmallMDenseConfigs;
}

// A config pinned with HIPDNN_MATMUL_NBITS_WMMA_CFG keeps its rows on the
// LDS-staged tile it names, so measurements of that tile are not redirected.
extern "C" int hip_matmul_nbits_wmma_smallm_claims(int64_t M, int64_t N,
                                                   int64_t K, int64_t bits,
                                                   int64_t block_size,
                                                   int64_t element_size_bytes) {
    if (!smallMDenseEnabled() || bits != 4 || element_size_bytes != 2 ||
        M < smallMDenseMinM() || M > smallMDenseMaxM() ||
        forcedWmmaConfig() >= 0)
        return 0;
    const int forced = smallMDenseForcedConfig();
    SmallMDenseLaunch p;
    return smallMDensePlan(forced >= 0 ? forced
                                       : smallMDenseDefaultConfig(M, N, K),
                           M, N, K, block_size, 0, &p)
               ? 1
               : 0;
}

extern "C" int hip_matmul_nbits_wmma_smallm(
    void* stream, int cfg, const void* A, const void* B, const void* scales,
    const void* zero_points, int zp_packed_u4, const void* bias, void* C,
    int64_t M, int64_t N, int64_t K, int64_t block_size) {
    if (cfg < 0) cfg = smallMDenseForcedConfig();
    if (cfg < 0) cfg = smallMDenseDefaultConfig(M, N, K);
    SmallMDenseLaunch p;
    if (!smallMDensePlan(cfg, M, N, K, block_size, zp_packed_u4, &p)) return -1;
    const int zp_mode =
        !zero_points ? 0 : zp_packed_u4 ? kSmallMZpU4 : kSmallMZpFp16;

    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(
        static_cast<unsigned>((N + p.c.tn * 16 - 1) / (p.c.tn * 16)),
        static_cast<unsigned>((M + p.c.tm * 16 - 1) / (p.c.tm * 16)));
    const dim3 block(static_cast<unsigned>(p.waves * 32));

#define SMALLM_DENSE_LAUNCH_ONE(TM, TN, CPW, DB, DA, FULL)                      \
    hipLaunchKernelGGL(                                                       \
        HIP_KERNEL_NAME(MatMulNBitsWMMA_SmallM_Dense<TM, TN, CPW, DB, DA, FULL>), \
        grid, block, p.lds_bytes, s, static_cast<int>(M), static_cast<int>(N), \
        static_cast<int>(K), p.per, static_cast<const _Float16*>(A),          \
        static_cast<const unsigned char*>(B), p.b_row_bytes,                  \
        static_cast<const _Float16*>(scales), zero_points, zp_mode,           \
        p.zp_stride, static_cast<const _Float16*>(bias), p.group_shift, p.ngk, \
        static_cast<_Float16*>(C))
#define SMALLM_DENSE_LAUNCH(ID, TM, TN, CPW, DB, DA)                            \
    case ID:                                                                  \
        if (p.full)                                                           \
            SMALLM_DENSE_LAUNCH_ONE(TM, TN, CPW, DB, DA, true);               \
        else                                                                  \
            SMALLM_DENSE_LAUNCH_ONE(TM, TN, CPW, DB, DA, false);              \
        break;
    (void)hipGetLastError();
    switch (cfg) { SMALLM_DENSE_CASES(SMALLM_DENSE_LAUNCH) }
#undef SMALLM_DENSE_LAUNCH
#undef SMALLM_DENSE_LAUNCH_ONE

    hipError_t err = hipGetLastError();
    if (err != hipSuccess)
        fprintf(stderr,
                "[custom_kernels] hip_matmul_nbits_wmma_smallm failed: %s\n",
                hipGetErrorString(err));
    return static_cast<int>(err);
}

#undef SMALLM_DENSE_CASES

// Tall row tiles over the same device-built tile list: one workgroup computes
// a whole (expert, row0, rows) slot x BN columns with the LDS-staged core, so
// an expert's weights are read once per BM rows instead of once per 16-64.
// Column-fastest order, as in the direct-B kernel, keeps the running
// workgroups on one expert's weights. The tile is the 4x4-warp-tile,
// two-deep-prefetch entry of the dense table (128 threads); C, and A or
// a_row_ids, are offset to the slot's first row, so the core sees a single
// row tile.
static constexpr int kTiledGroupedBm = HIP_MATMUL_NBITS_TILED_GROUPED_ROWS;
static constexpr int kTiledGroupedBn = 128;

// VARIANT packs the GemmFp16U4ImplX pipeline options as in WmmaConfig::variant
// (bits 0-6; the CU-mode bit is not supported here).
template <int VARIANT>
__global__
__attribute__((amdgpu_flat_work_group_size(
    GEMM_WG_SZ(kTiledGroupedBm, kTiledGroupedBn, 4, 4),
    GEMM_WG_SZ(kTiledGroupedBm, kTiledGroupedBn, 4, 4))))
__attribute__((amdgpu_waves_per_eu(1)))
void MatMulNBitsWMMA_Tiled_Grouped(
    int N, int K,
    const _Float16* __restrict__ A,
    const int32_t* __restrict__ a_row_ids,
    const unsigned char* __restrict__ B, int b_row_bytes,
    const _Float16* __restrict__ scales,
    const _Float16* __restrict__ bias,
    const int32_t* __restrict__ expert_row_offsets,
    const int32_t* __restrict__ row_tiles,
    const int32_t* __restrict__ num_row_tiles,
    int group_size, int num_groups_k,
    _Float16* __restrict__ C)
{
    static_assert((VARIANT & kWmmaVariantCuMode) == 0, "no CU-mode build");
    const int slot = static_cast<int>(blockIdx.y);
    if (slot >= *num_row_tiles) return;
    const int expert = row_tiles[3 * slot];
    const int rows = row_tiles[3 * slot + 2];
    const size_t row0 = static_cast<size_t>(expert_row_offsets[expert]) +
                        static_cast<size_t>(row_tiles[3 * slot + 1]);
    const size_t e_cols = static_cast<size_t>(expert) * N;
    GemmFp16U4ImplX<kTiledGroupedBm, kTiledGroupedBn, 4, 4, /*USE_ZEROS=*/false,
                    /*BOUNDS_CHECK=*/true, /*BK_IN=*/32,
                    WMMAX_VARIANT_ARGS(VARIANT), /*GROUPED_P=*/true>(
        rows, N, K, a_row_ids ? A : A + row0 * K, K, B + e_cols * b_row_bytes,
        scales + e_cols * num_groups_k, nullptr, group_size, num_groups_k,
        C + row0 * N, N, /*swizzle_n=*/1, b_row_bytes, /*fixed_row_tile=*/0,
        bias ? bias + e_cols : nullptr, a_row_ids ? a_row_ids + row0 : nullptr);
}
#undef WMMAX_VARIANT_ARGS

// Two-deep prefetch on every device. gfx12 adds the XOR LDS swizzle (variant
// 65): 12% faster on both Qwen MoE expert GEMMs on gfx1201, where the other
// pipeline options measured slower. Uniform-base addressing (ADDR_P) would gain
// another 1-2% but cannot serve the a_row_ids gather that fc1 uses.
static constexpr int kTiledGroupedVariant = 1;
static constexpr int kTiledGroupedVariantGfx12 = 65;

// Cached per device ordinal like hipdnn_device_wave_size().
static bool tiledGroupedGfx12() {
    constexpr int kMaxCachedDevices = 16;
    static std::atomic<int> cached[kMaxCachedDevices] = {};
    auto probe = [](int d) {
        hipDeviceProp_t p;
        return hipGetDeviceProperties(&p, d) == hipSuccess &&
               std::strncmp(p.gcnArchName, "gfx12", 5) == 0;
    };
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) return false;
    if (dev >= kMaxCachedDevices) return probe(dev);
    if (cached[dev] == 0) cached[dev] = probe(dev) ? 2 : 1;
    return cached[dev] == 2;
}

extern "C" int hip_matmul_nbits_wmma_tiled_grouped_supported(
    int64_t N, int64_t K, int64_t bits, int64_t block_size,
    int64_t element_size_bytes) {
  return !hipdnn_device_is_wave64() && bits == 4 && element_size_bytes == 2 &&
                 N > 0 && K > 0 && (K % 32) == 0 && block_size >= 32 &&
                 (block_size & (block_size - 1)) == 0
             ? 1
             : 0;
}

extern "C" int hip_matmul_nbits_wmma_tiled_grouped(
    void* stream, const void* A, const void* a_row_ids, const void* B,
    const void* scales, const void* bias, const void* expert_row_offsets,
    const void* row_tiles,
    const void* num_row_tiles, void* output, int64_t max_row_tiles, int64_t N,
    int64_t K, int64_t bits, int64_t block_size, int64_t element_size_bytes) {
  if (max_row_tiles <= 0 || N <= 0 || K <= 0) return 0;
  if (!hip_matmul_nbits_wmma_tiled_grouped_supported(N, K, bits, block_size,
                                                     element_size_bytes))
    return -1;

  const int ngk = static_cast<int>((K + block_size - 1) / block_size);
  const int b_row_bytes = static_cast<int>((K + 1) / 2);
  const dim3 grid(static_cast<unsigned>((N + kTiledGroupedBn - 1) / kTiledGroupedBn),
                  static_cast<unsigned>(max_row_tiles));
  auto kernel = tiledGroupedGfx12()
                    ? MatMulNBitsWMMA_Tiled_Grouped<kTiledGroupedVariantGfx12>
                    : MatMulNBitsWMMA_Tiled_Grouped<kTiledGroupedVariant>;
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      kernel, grid, dim3(GEMM_WG_SZ(kTiledGroupedBm, kTiledGroupedBn, 4, 4)), 0,
      static_cast<hipStream_t>(stream), static_cast<int>(N),
      static_cast<int>(K), static_cast<const _Float16*>(A),
      static_cast<const int32_t*>(a_row_ids),
      static_cast<const unsigned char*>(B), b_row_bytes,
      static_cast<const _Float16*>(scales), static_cast<const _Float16*>(bias),
      static_cast<const int32_t*>(expert_row_offsets),
      static_cast<const int32_t*>(row_tiles),
      static_cast<const int32_t*>(num_row_tiles), static_cast<int>(block_size),
      ngk, static_cast<_Float16*>(output));

  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr,
            "[custom_kernels] hip_matmul_nbits_wmma_tiled_grouped failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

/* fp16 GEMM kernel entry (for pre-dequantized B, FUSED_DQ=false) */

template <int BM_T = 128, int BN_T = 128, int WT_M = 2, int WT_N = 2,
          int WAVES_EU = 8, bool BC = false,
          int BK_T = BM_T / (WT_M * WT_N)>
__global__
__attribute__((amdgpu_flat_work_group_size(
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N),
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N))))
__attribute__((amdgpu_waves_per_eu(WAVES_EU)))
void MatMulNBitsFp16GEMM(
    int M, int N, int K,
    const _Float16* __restrict__ A, int lda,
    const _Float16* __restrict__ B_fp16,
    _Float16* __restrict__ C, int ldc,
    int swizzle_n = 4)
{
    GemmFp16U4Impl<BM_T, BN_T, WT_M, WT_N, false, BC, false, BK_T>(
        M, N, K, A, lda, B_fp16, nullptr, nullptr,
        0, 0, C, ldc, swizzle_n);
}

/* -----------------------------------------------------------------------
 * WMMA Autotune: config table, dispatch, benchmark, cache
 *
 * Tile shapes: 64x64, 64x128, 128x64, 128x128, 128x256, 256x128
 *              + 64x32, 128x32 (WT2x1, small-N only)
 * Swizzle values: 2, 4, 8, 16, 32, 64 (not all combos)
 * Warp-tile variants: WT2x2 (default), WT4x2 (256x128), WT2x1 (64x32/128x32)
 * Each tile × swizzle combo appears in fused and separate-dequant variants.
 * Autotune benchmarks applicable configs and picks the fastest.
 * BN<64 tiles (WT2x1) are skipped when N > 2*BN (i.e. N>64).
 * ----------------------------------------------------------------------- */

struct WmmaConfig {
    int  bm, bn;
    int  swizzle_n;
    bool fused;
    int  wt_m = 2, wt_n = 2;
    // 0 means the default bm/(wt_m*wt_n). WT2x4 needs it set explicitly: the
    // default would be 16, and a K-step of 16 doubles the barrier count.
    int  bk = 0;
    // Extended entry (WMMA_EXT_CONFIGS): selected only through the LUT, or by
    // the sweep on a device whose LUT names extended configs.
    bool ext = false;
    // Pipeline options of GemmFp16U4ImplX, bitwise: 1 two-deep global
    // prefetch, 2 uniform base + 32-bit offsets, 4 store-first, 8/16/24
    // sched_group_barrier mode 1/2/3, 32 staged epilogue, 64 XOR LDS swizzle,
    // 128 CU mode. 0 on an extended entry runs the shipped core.
    int  variant = 0;
};

static constexpr bool wmmaConfigIsExt(const WmmaConfig& c) { return c.ext; }

// The extended entries were measured and verified on gfx1151 and gfx1201, so
// only those devices run them; every other device keeps the original entries.
// gcnArchName may carry feature suffixes ("gfx1151:xnack-"). Cached per device
// ordinal like hipdnn_device_wave_size().
static bool wmmaExtDevice() {
    constexpr int kMaxCachedDevices = 16;
    // 0 == not probed yet, 1 == no, 2 == yes.
    static int cached[kMaxCachedDevices] = {};

    auto probe = [](int d) {
        hipDeviceProp_t p;
        if (hipGetDeviceProperties(&p, d) != hipSuccess) return false;
        const bool known = std::strncmp(p.gcnArchName, "gfx1151", 7) == 0 ||
                           std::strncmp(p.gcnArchName, "gfx1201", 7) == 0;
        return known &&
               (p.gcnArchName[7] == '\0' || p.gcnArchName[7] == ':');
    };

    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0) return false;
    if (dev >= kMaxCachedDevices) return probe(dev);
    if (cached[dev] == 0) cached[dev] = probe(dev) ? 2 : 1;
    return cached[dev] == 2;
}

// Extended fused int4 entries: (bm, bn, wt_m, wt_n, bk, variant, swizzle).
// Measured prefill winners, reachable only through a LUT that names them; see
// "Extended WMMA entries" in docs/design/custom_kernel_design.md. (geometry,
// swizzle, variant) must be unique among them so the LUT can name each one
// (checked below). The swizzle is a launch argument, so entries that differ
// only in it share one set of kernels.
#define WMMA_EXT_CONFIGS(X)                     \
    X( 32,  32, 1, 2, 64,   0,  4)              \
    X(128,  64, 2, 4, 64,   3,  4)              \
    X(128, 128, 2, 4, 32, 116,  4)              \
    X(128, 128, 2, 4, 64, 124,  4)              \
    X(128, 128, 2, 4, 64, 100,  4)              \
    X(128, 128, 4, 4, 32,   1,  4)              \
    X(128, 128, 4, 4, 32,   3,  4)              \
    X(128, 128, 2, 4, 64,  67,  4)              \
    X(128, 256, 2, 4, 32,  92,  4)              \
    X( 64,  64, 2, 2, 32, 129,  4)              \
    X(128, 128, 4, 4, 32, 102,  4)              \
    X(128,  64, 2, 4, 64, 131,  4)              \
    X(128, 128, 4, 4, 32,  92,  4)              \
    X(128, 128, 2, 4, 64, 193,  4)              \
    X(128, 128, 4, 4, 32, 100,  4)              \
    X(128, 128, 2, 4, 64,  94,  4)              \
    X(128, 256, 2, 4, 32, 126,  4)              \
    X(128, 128, 2, 4, 64,  97,  4)              \
    X(128, 256, 2, 4, 32, 124,  4)              \
    X(128, 128, 4, 4, 32,  35,  4)              \
    X(128, 128, 4, 4, 32,  60,  4)              \
    X(128, 128, 2, 4, 64,  92,  4)              \
    X( 64,  64, 2, 2, 32,   1,  4)              \
    X(128,  64, 2, 4, 64,   6,  4)              \
    X(128, 128, 4, 4, 32,  65,  4)              \
    X(128, 128, 2, 4, 32,  33,  4)              \
    X(128, 256, 2, 4, 32,  94,  4)              \
    X(128, 128, 4, 4, 32,  33,  4)              \
    X(128, 128, 2, 4, 64,  67, 16)              \
    X(128,  64, 2, 4, 64, 131,  8)              \
    X(128, 128, 2, 4, 64,  94,  8)              \
    X(128, 128, 4, 4, 32, 100,  1)              \
    X(128, 128, 4, 4, 32, 196, 16)              \
    X(128, 128, 4, 4, 32,   3,  1)              \
    X(128, 128, 2, 4, 64, 225,  1)              \
    X(128,  64, 2, 4, 64,   3,  1)

static constexpr WmmaConfig kWmmaConfigs[] = {
    // --- fused dequant + GEMM ---
    { 64,  64,  2, true}, { 64,  64,  4, true}, { 64,  64,  8, true}, { 64,  64, 16, true},
    { 64, 128,  2, true}, { 64, 128,  4, true}, { 64, 128,  8, true}, { 64, 128, 16, true},
    {128,  64,  2, true}, {128,  64,  4, true}, {128,  64,  8, true}, {128,  64, 16, true},
    {128, 128,  2, true}, {128, 128,  4, true}, {128, 128,  8, true}, {128, 128, 16, true}, {128, 128, 32, true},
    {128, 256,  4, true}, {128, 256,  8, true}, {128, 256, 16, true},
    {128, 128, 64, true},
    {128, 256, 32, true},
    // --- WT_M=4 fused (256x128 tile, higher compute-to-smem ratio) ---
    {256, 128,  4, true, 4, 2}, {256, 128,  8, true, 4, 2},
    {256, 128, 16, true, 4, 2}, {256, 128, 32, true, 4, 2},
    // --- WT_M=2, WT_N=1 fused (BN=32 — optimized for small N) ---
    { 64,  32,  4, true, 2, 1}, { 64,  32,  8, true, 2, 1},
    {128,  32,  4, true, 2, 1}, {128,  32,  8, true, 2, 1},
    // --- WT_N=4 fused, explicit BK=32 (fewer LDS reads per WMMA, and half the
    //     threads per workgroup so two workgroups share a WGP and one can issue
    //     WMMA while the other sits at its barrier). Requires group_size % 16.
    {128, 128,  4, true, 2, 4, 32}, {128, 128,  8, true, 2, 4, 32},
    {128, 128, 16, true, 2, 4, 32}, {128, 128, 32, true, 2, 4, 32},
    {128, 256,  4, true, 2, 4, 32}, {128, 256,  8, true, 2, 4, 32},
    {128, 256, 16, true, 2, 4, 32}, {128, 256, 32, true, 2, 4, 32},
    // BK=64 is not an option here: double-buffered (BM+BN)x(BK+8) halfs exceeds
    // the 64 KB per-workgroup LDS limit for both of these tiles.
    // --- WT_M=4, WT_N=4 fused, BK=32: 16 WMMA per 8 fragment loads, the best
    //     Matrix-Core-to-LDS ratio in the table, at 4 waves and ~190 VGPR per
    //     workgroup. Requires group_size % 32. ---
    {128, 128,  4, true, 4, 4, 32}, {128, 128,  8, true, 4, 4, 32},
    {128, 128, 16, true, 4, 4, 32}, {128, 128, 32, true, 4, 4, 32},
    // --- separate dequant + fp16 GEMM ---
    { 64,  64,  2, false}, { 64,  64,  4, false}, { 64,  64,  8, false}, { 64,  64, 16, false},
    { 64, 128,  2, false}, { 64, 128,  4, false}, { 64, 128,  8, false}, { 64, 128, 16, false},
    {128,  64,  2, false}, {128,  64,  4, false}, {128,  64,  8, false}, {128,  64, 16, false},
    {128, 128,  2, false}, {128, 128,  4, false}, {128, 128,  8, false}, {128, 128, 16, false}, {128, 128, 32, false},
    {128, 256,  4, false}, {128, 256,  8, false}, {128, 256, 16, false},
    {128, 128, 64, false},
    {128, 256, 32, false},
    // --- WT_M=4 separate dequant (256x128 tile) ---
    {256, 128,  4, false, 4, 2}, {256, 128,  8, false, 4, 2},
    {256, 128, 16, false, 4, 2}, {256, 128, 32, false, 4, 2},
    // --- WT_M=2, WT_N=1 separate dequant (BN=32 — for small N) ---
    { 64,  32,  4, false, 2, 1}, { 64,  32,  8, false, 2, 1},
    {128,  32,  4, false, 2, 1}, {128,  32,  8, false, 2, 1},
    // --- extended fused entries; appended so existing indices keep their
    //     meaning for HIPDNN_MATMUL_NBITS_WMMA_CFG and profiling scripts ---
#define WMMA_EXT_ENTRY(BM, BN, WM, WN, BK, VAR, SW) \
    {BM, BN, SW, true, WM, WN, BK, true, VAR},
    WMMA_EXT_CONFIGS(WMMA_EXT_ENTRY)
#undef WMMA_EXT_ENTRY
};
static constexpr int kNumWmmaConfigs =
    static_cast<int>(sizeof(kWmmaConfigs) / sizeof(kWmmaConfigs[0]));

static constexpr bool wmmaExtConfigsUnique() {
    for (int i = 0; i < kNumWmmaConfigs; i++)
        for (int j = i + 1; j < kNumWmmaConfigs; j++) {
            const WmmaConfig& a = kWmmaConfigs[i];
            const WmmaConfig& b = kWmmaConfigs[j];
            if (a.ext && b.ext && a.bm == b.bm && a.bn == b.bn &&
                a.swizzle_n == b.swizzle_n && a.wt_m == b.wt_m &&
                a.wt_n == b.wt_n && a.bk == b.bk && a.variant == b.variant)
                return false;
        }
    return true;
}
static_assert(wmmaExtConfigsUnique(), "two extended WMMA entries share a LUT name");

static constexpr int wmmaThreads(const WmmaConfig& c) {
    return (c.bm / (16 * c.wt_m)) * (c.bn / (16 * c.wt_n)) * 32;
}
static constexpr int wmmaBk(const WmmaConfig& c) {
    return c.bk ? c.bk : c.bm / (c.wt_m * c.wt_n);
}
// Nibbles of B one thread stages per K-step. They are contiguous in k and share
// a single scale/zero fetch, so the config is only valid when a quant group
// covers them: group_size % this == 0.
static constexpr int wmmaBNibblesPerThread(const WmmaConfig& c) {
    return c.bn * wmmaBk(c) / wmmaThreads(c);
}
static bool wmmaConfigApplies(const WmmaConfig& c, int N, int gs) {
    // Every path to a launch passes here: LUT answers, sweep candidates,
    // HIPDNN_MATMUL_NBITS_WMMA_CFG and an explicit config index.
    if (wmmaConfigIsExt(c) && !wmmaExtDevice()) return false;
    // The narrow-tile policy predates the extended entries; those were measured
    // at wide N and only reach a shape through the LUT or the sweep timing.
    if (!wmmaConfigIsExt(c) && c.bn < 64 && N > 2 * c.bn) return false;
    return gs % wmmaBNibblesPerThread(c) == 0;
}

// Whether a config may serve this shape at all. Both the autotune and the
// launch consult this, so a config that cannot produce the right answer is
// never timed and never cached.
//
// K % BK == 0 is a correctness requirement, not a preference: the kernel walks
// K in whole BK-wide tiles with no tail predication, so a partial final tile
// reads past the end of the dequantized B and accumulates garbage. The
// dispatcher's own gate is only K % 32 == 0, which is enough for every config
// except the two BN=32 (WT2x1) tile shapes -- those have BK = 64. The gap was
// invisible for a long time because BN=32 is only considered when N <= 64, and
// no shape in a real checkpoint is that narrow: it reproduces at K=32 or K=96
// with N=64, where it cost ~97% relative error.
static bool wmmaConfigSupported(const WmmaConfig& c, int N, int K, int gs) {
    if (!wmmaConfigApplies(c, N, gs)) return false;
    return K % wmmaBk(c) == 0;
}

// launchDequant uses grid.y = N. HIP caps maxGridSize[1] (65536 on gfx1201);
// a !fused config that won at a smaller donor N is unlaunchable for lm_head
// (N=128256). Cached once so LUT validation and the online tuner share it.
static int dequantMaxGridY() {
    static const int y = [] {
        int dev = 0;
        hipDeviceProp_t p{};
        if (hipGetDevice(&dev) != hipSuccess ||
            hipGetDeviceProperties(&p, dev) != hipSuccess || p.maxGridSize[1] <= 0)
            return 65536;
        return p.maxGridSize[1];
    }();
    return y;
}

// Query-shape launchability for LUT nearest and the online sweep. A config that
// is legal at a nearby measured point can still be illegal here (padded stride,
// BK vs K, dequant grid.y). Validators must use this so resolve walks outwards
// instead of handing production an unlaunchable winner.
static bool wmmaConfigLaunchable(const WmmaConfig& c, int /*M*/, int N, int K,
                                 int gs, int b_row_bytes) {
    if (!wmmaConfigSupported(c, N, K, gs)) return false;
    // Separate dequant has no stride argument; padded B must stay fused.
    if (b_row_bytes != 0 && !c.fused) return false;
    if (!c.fused && N > dequantMaxGridY()) return false;
    return true;
}

// Config to fall back on when the requested one cannot serve the shape.
// Config 9 ({128, 64, sw=4, fused}, BK = 32) is the historical default and is
// supported for every K the dispatcher lets through; the scan is there so this
// still returns something valid if the table is reordered.
static int wmmaFallbackConfig(int N, int K, int gs) {
    if (wmmaConfigSupported(kWmmaConfigs[9], N, K, gs)) return 9;
    for (int cid = 0; cid < kNumWmmaConfigs; cid++)
        if (wmmaConfigSupported(kWmmaConfigs[cid], N, K, gs)) return cid;
    return 9;
}

/* WMMA half of the LUT bridge; see the GEMV half above kGemvConfigs for the
 * cache-then-LUT-then-sweep ordering this serves. */

// Full query shape so the validator can reject configs that only work at a
// nearby donor point (see wmmaConfigLaunchable).
struct MatmulNbitsWmmaLutCtx {
    int m;
    int n;
    int k;
    int gs;
    int b_row_bytes;
};

static int wmmaConfigFromGeometry(const matmul_lut::WmmaAnswer& g,
                                  const MatmulNbitsWmmaLutCtx& ctx) {
    for (int cid = 0; cid < kNumWmmaConfigs; cid++) {
        const WmmaConfig& c = kWmmaConfigs[cid];
        if (c.bm != g.bm || c.bn != g.bn || c.swizzle_n != g.swizzle_n ||
            c.wt_m != g.wt_m || c.wt_n != g.wt_n || c.fused != g.fused)
            continue;
        if (wmmaBk(c) != g.bk) continue;
        if (c.ext != g.ext || c.variant != g.variant) continue;
        if (!wmmaConfigLaunchable(c, ctx.m, ctx.n, ctx.k, ctx.gs,
                                  ctx.b_row_bytes))
            return -1;
        return cid;
    }
    return -1;
}

static bool matmulNbitsWmmaValidator(void* ctx, const matmul_lut::WmmaAnswer& g) {
    const auto* c = static_cast<const MatmulNbitsWmmaLutCtx*>(ctx);
    return wmmaConfigFromGeometry(g, *c) >= 0;
}

// Returns a kWmmaConfigs index from the LUT, or -1 on a miss.
static int matmulNbitsLutWmmaConfig(int M, int N, int K, int gs, bool has_zp,
                           int b_row_bytes) {
    if (!matmulNbitsLutLookupEnabled()) return -1;   // online mode: sweep, skip the LUT
    matmul_lut::Request req;
    req.phase = matmul_lut::Phase::Prefill;
    req.bits = 4;
    req.m = M;
    req.n = N;
    req.k = K;
    req.group_size = gs;
    req.has_zp = has_zp;
    req.b_row_bytes = b_row_bytes;
    MatmulNbitsWmmaLutCtx ctx{M, N, K, gs, b_row_bytes};
    const matmul_lut::Result r =
        matmul_lut::resolve(req, matmulNbitsWmmaValidator, nullptr, &ctx);
    if (r.source == matmul_lut::Source::None) return -1;
    const int cid = wmmaConfigFromGeometry(r.wmma, ctx);
    if (cid >= 0)
        MATMUL_NBITS_AUTOTUNE_LOG(
            "[custom_kernels] LUT hit (src=%d d=%.3f) M=%d N=%d K=%d gs=%d "
            "stride=%d -> config[%d]\n",
            static_cast<int>(r.source), r.distance, M, N, K, gs, b_row_bytes,
            cid);
    return cid;
}

static void launchDequant(
    hipStream_t stream,
    const unsigned char* B_packed, const _Float16* scales,
    const _Float16* zeros, _Float16* B_fp16,
    int N, int K, int gs, int ngk)
{
    constexpr int DQ_THR = 256;
    int k_groups = (K + DQ_THR * 8 - 1) / (DQ_THR * 8);
    dim3 dq_grid(static_cast<unsigned>(k_groups), static_cast<unsigned>(N));
    dim3 dq_block(DQ_THR);
    hipLaunchKernelGGL(dequant_u4_to_fp16, dq_grid, dq_block, 0, stream,
                       B_packed, scales, zeros, B_fp16, N, K, gs, ngk);
}

template <int BM, int BN, int WM, int WN, int BK, int VAR>
static void launchWmmaExt(
    hipStream_t stream, int M, int N, int K,
    const _Float16* A, int lda, const unsigned char* B,
    const _Float16* scales, const _Float16* zeros, int gs, int ngk,
    _Float16* C, int ldc, bool has_zp, int swizzle_n, int b_row_bytes)
{
    const bool bc = (M % BM != 0) || (N % BN != 0);
    dim3 grid(static_cast<unsigned>((N + BN - 1) / BN),
              static_cast<unsigned>((M + BM - 1) / BM));
    dim3 block(GEMM_WG_SZ(BM, BN, WM, WN));
#define WMMA_EXT_LAUNCH(KERNEL)                                                \
    hipLaunchKernelGGL(HIP_KERNEL_NAME(KERNEL), grid, block, 0, stream, M, N, \
                       K, A, lda, B, scales, zeros, gs, ngk, C, ldc,           \
                       swizzle_n, b_row_bytes)
    if constexpr (VAR == 0) {
        if (has_zp && bc)  WMMA_EXT_LAUNCH((MatMulNBitsWMMA_ZP<BM, BN, WM, WN, 1, true, BK>));
        else if (has_zp)   WMMA_EXT_LAUNCH((MatMulNBitsWMMA_ZP<BM, BN, WM, WN, 1, false, BK>));
        else if (bc)       WMMA_EXT_LAUNCH((MatMulNBitsWMMA_NoZP<BM, BN, WM, WN, 1, true, BK>));
        else               WMMA_EXT_LAUNCH((MatMulNBitsWMMA_NoZP<BM, BN, WM, WN, 1, false, BK>));
    } else if constexpr ((VAR & kWmmaVariantCuMode) != 0) {
        if (has_zp && bc)  WMMA_EXT_LAUNCH((MatMulNBitsWMMAX_ZP_CU<BM, BN, WM, WN, true, BK, VAR>));
        else if (has_zp)   WMMA_EXT_LAUNCH((MatMulNBitsWMMAX_ZP_CU<BM, BN, WM, WN, false, BK, VAR>));
        else if (bc)       WMMA_EXT_LAUNCH((MatMulNBitsWMMAX_NoZP_CU<BM, BN, WM, WN, true, BK, VAR>));
        else               WMMA_EXT_LAUNCH((MatMulNBitsWMMAX_NoZP_CU<BM, BN, WM, WN, false, BK, VAR>));
    } else {
        if (has_zp && bc)  WMMA_EXT_LAUNCH((MatMulNBitsWMMAX_ZP<BM, BN, WM, WN, true, BK, VAR>));
        else if (has_zp)   WMMA_EXT_LAUNCH((MatMulNBitsWMMAX_ZP<BM, BN, WM, WN, false, BK, VAR>));
        else if (bc)       WMMA_EXT_LAUNCH((MatMulNBitsWMMAX_NoZP<BM, BN, WM, WN, true, BK, VAR>));
        else               WMMA_EXT_LAUNCH((MatMulNBitsWMMAX_NoZP<BM, BN, WM, WN, false, BK, VAR>));
    }
#undef WMMA_EXT_LAUNCH
}

static void launchWmmaConfig(
    int config_id, hipStream_t stream,
    int M, int N, int K,
    const _Float16* A, int lda,
    const unsigned char* B,
    const _Float16* scales, const _Float16* zeros,
    int gs, int ngk,
    _Float16* C, int ldc, bool has_zp,
    _Float16* B_fp16_buf = nullptr, int b_row_bytes = 0)
{
    if (!wmmaConfigSupported(kWmmaConfigs[config_id], N, K, gs))
        config_id = wmmaFallbackConfig(N, K, gs);

    auto& c = kWmmaConfigs[config_id];
    bool need_bc = (M % c.bm != 0) || (N % c.bn != 0);

    if (wmmaConfigIsExt(c)) {
#define WMMA_EXT_CASE(BM, BN, WM, WN, BK, VAR, SW)                             \
        if (c.bm == BM && c.bn == BN && c.wt_m == WM && c.wt_n == WN &&      \
            wmmaBk(c) == BK && c.variant == VAR) {                           \
            launchWmmaExt<BM, BN, WM, WN, BK, VAR>(                          \
                stream, M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc,  \
                has_zp, c.swizzle_n, b_row_bytes);                           \
            return;                                                          \
        }
        WMMA_EXT_CONFIGS(WMMA_EXT_CASE)
#undef WMMA_EXT_CASE
        return;
    }

    if (!c.fused) {
        launchDequant(stream, B, scales, zeros, B_fp16_buf, N, K, gs, ngk);

#define FP16_GEMM_LAUNCH(BM_V, BN_V, BC_V) do { \
    constexpr int WM_ = BM_V / (2 * 16); \
    constexpr int WN_ = BN_V / (2 * 16); \
    constexpr int THR_ = WM_ * WN_ * 32; \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V), \
               static_cast<unsigned>((M + BM_V - 1) / BM_V)); \
    dim3 block_(THR_); \
    hipLaunchKernelGGL( \
        HIP_KERNEL_NAME(MatMulNBitsFp16GEMM<BM_V, BN_V, 2, 2, 8, BC_V>), \
        grid_, block_, 0, stream, \
        M, N, K, A, lda, B_fp16_buf, C, ldc, c.swizzle_n); \
} while(0)

#define FP16_TILE_CASE(BM_V, BN_V) \
    if (need_bc) FP16_GEMM_LAUNCH(BM_V, BN_V, true); \
    else         FP16_GEMM_LAUNCH(BM_V, BN_V, false)

#define FP16_GEMM_LAUNCH_WT4(BM_V, BN_V, BC_V) do { \
    constexpr int WM_ = BM_V / (4 * 16); \
    constexpr int WN_ = BN_V / (2 * 16); \
    constexpr int THR_ = WM_ * WN_ * 32; \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V), \
               static_cast<unsigned>((M + BM_V - 1) / BM_V)); \
    dim3 block_(THR_); \
    hipLaunchKernelGGL( \
        HIP_KERNEL_NAME(MatMulNBitsFp16GEMM<BM_V, BN_V, 4, 2, 6, BC_V>), \
        grid_, block_, 0, stream, \
        M, N, K, A, lda, B_fp16_buf, C, ldc, c.swizzle_n); \
} while(0)

#define FP16_TILE_CASE_WT4(BM_V, BN_V) \
    if (need_bc) FP16_GEMM_LAUNCH_WT4(BM_V, BN_V, true); \
    else         FP16_GEMM_LAUNCH_WT4(BM_V, BN_V, false)

#define FP16_GEMM_LAUNCH_WT21(BM_V, BN_V, BC_V) do { \
    constexpr int WM_ = BM_V / (2 * 16); \
    constexpr int WN_ = BN_V / (1 * 16); \
    constexpr int THR_ = WM_ * WN_ * 32; \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V), \
               static_cast<unsigned>((M + BM_V - 1) / BM_V)); \
    dim3 block_(THR_); \
    hipLaunchKernelGGL( \
        HIP_KERNEL_NAME(MatMulNBitsFp16GEMM<BM_V, BN_V, 2, 1, 8, BC_V>), \
        grid_, block_, 0, stream, \
        M, N, K, A, lda, B_fp16_buf, C, ldc, c.swizzle_n); \
} while(0)

#define FP16_TILE_CASE_WT21(BM_V, BN_V) \
    if (need_bc) FP16_GEMM_LAUNCH_WT21(BM_V, BN_V, true); \
    else         FP16_GEMM_LAUNCH_WT21(BM_V, BN_V, false)

#define FP16_GEMM_LAUNCH_WT24(BM_V, BN_V, BK_V, BC_V) do { \
    constexpr int WM_ = BM_V / (2 * 16); \
    constexpr int WN_ = BN_V / (4 * 16); \
    constexpr int THR_ = WM_ * WN_ * 32; \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V), \
               static_cast<unsigned>((M + BM_V - 1) / BM_V)); \
    dim3 block_(THR_); \
    hipLaunchKernelGGL( \
        HIP_KERNEL_NAME(MatMulNBitsFp16GEMM<BM_V, BN_V, 2, 4, 8, BC_V, BK_V>), \
        grid_, block_, 0, stream, \
        M, N, K, A, lda, B_fp16_buf, C, ldc, c.swizzle_n); \
} while(0)

#define FP16_TILE_CASE_WT24(BM_V, BN_V, BK_V) \
    if (need_bc) FP16_GEMM_LAUNCH_WT24(BM_V, BN_V, BK_V, true); \
    else         FP16_GEMM_LAUNCH_WT24(BM_V, BN_V, BK_V, false)

        const int c_bk = wmmaBk(c);
        if      (c.wt_m == 2 && c.wt_n == 4 && c.bm == 128 && c.bn == 128 && c_bk == 32)
                                                  FP16_TILE_CASE_WT24(128, 128, 32);
        else if (c.wt_m == 2 && c.wt_n == 4 && c.bm == 128 && c.bn == 256 && c_bk == 32)
                                                  FP16_TILE_CASE_WT24(128, 256, 32);
        else if (c.wt_m == 4 && c.bm == 256 && c.bn == 128)
                                                  FP16_TILE_CASE_WT4(256, 128);
        else if (c.wt_n == 1 && c.bm == 128 && c.bn == 32)
                                                  FP16_TILE_CASE_WT21(128, 32);
        else if (c.wt_n == 1 && c.bm ==  64 && c.bn == 32)
                                                  FP16_TILE_CASE_WT21( 64, 32);
        else if (c.bm ==  64 && c.bn ==  64) FP16_TILE_CASE( 64,  64);
        else if (c.bm ==  64 && c.bn == 128) FP16_TILE_CASE( 64, 128);
        else if (c.bm == 128 && c.bn ==  64) FP16_TILE_CASE(128,  64);
        else if (c.bm == 128 && c.bn == 256) FP16_TILE_CASE(128, 256);
        else                                  FP16_TILE_CASE(128, 128);

#undef FP16_TILE_CASE_WT24
#undef FP16_GEMM_LAUNCH_WT24
#undef FP16_TILE_CASE_WT21
#undef FP16_GEMM_LAUNCH_WT21
#undef FP16_TILE_CASE_WT4
#undef FP16_GEMM_LAUNCH_WT4
#undef FP16_TILE_CASE
#undef FP16_GEMM_LAUNCH
        return;
    }

#define WMMA_LAUNCH(BM_V, BN_V, BC_V) do { \
    constexpr int WM_ = BM_V / (2 * 16); \
    constexpr int WN_ = BN_V / (2 * 16); \
    constexpr int THR_ = WM_ * WN_ * 32; \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V), \
               static_cast<unsigned>((M + BM_V - 1) / BM_V)); \
    dim3 block_(THR_); \
    if (has_zp) { \
        hipLaunchKernelGGL( \
            HIP_KERNEL_NAME(MatMulNBitsWMMA_ZP<BM_V, BN_V, 2, 2, 8, BC_V>), \
            grid_, block_, 0, stream, \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n, \
            b_row_bytes); \
    } else { \
        hipLaunchKernelGGL( \
            HIP_KERNEL_NAME(MatMulNBitsWMMA_NoZP<BM_V, BN_V, 2, 2, 8, BC_V>), \
            grid_, block_, 0, stream, \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n, \
            b_row_bytes); \
    } \
} while(0)

#define WMMA_TILE_CASE(BM_V, BN_V) \
    if (need_bc) WMMA_LAUNCH(BM_V, BN_V, true); \
    else         WMMA_LAUNCH(BM_V, BN_V, false)

#define WMMA_LAUNCH_WT4(BM_V, BN_V, BC_V) do { \
    constexpr int WM_ = BM_V / (4 * 16); \
    constexpr int WN_ = BN_V / (2 * 16); \
    constexpr int THR_ = WM_ * WN_ * 32; \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V), \
               static_cast<unsigned>((M + BM_V - 1) / BM_V)); \
    dim3 block_(THR_); \
    if (has_zp) { \
        hipLaunchKernelGGL( \
            HIP_KERNEL_NAME(MatMulNBitsWMMA_ZP<BM_V, BN_V, 4, 2, 6, BC_V>), \
            grid_, block_, 0, stream, \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n, \
            b_row_bytes); \
    } else { \
        hipLaunchKernelGGL( \
            HIP_KERNEL_NAME(MatMulNBitsWMMA_NoZP<BM_V, BN_V, 4, 2, 6, BC_V>), \
            grid_, block_, 0, stream, \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n, \
            b_row_bytes); \
    } \
} while(0)

#define WMMA_TILE_CASE_WT4(BM_V, BN_V) \
    if (need_bc) WMMA_LAUNCH_WT4(BM_V, BN_V, true); \
    else         WMMA_LAUNCH_WT4(BM_V, BN_V, false)

#define WMMA_LAUNCH_WT21(BM_V, BN_V, BC_V) do { \
    constexpr int WM_ = BM_V / (2 * 16); \
    constexpr int WN_ = BN_V / (1 * 16); \
    constexpr int THR_ = WM_ * WN_ * 32; \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V), \
               static_cast<unsigned>((M + BM_V - 1) / BM_V)); \
    dim3 block_(THR_); \
    if (has_zp) { \
        hipLaunchKernelGGL( \
            HIP_KERNEL_NAME(MatMulNBitsWMMA_ZP<BM_V, BN_V, 2, 1, 8, BC_V>), \
            grid_, block_, 0, stream, \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n, \
            b_row_bytes); \
    } else { \
        hipLaunchKernelGGL( \
            HIP_KERNEL_NAME(MatMulNBitsWMMA_NoZP<BM_V, BN_V, 2, 1, 8, BC_V>), \
            grid_, block_, 0, stream, \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n, \
            b_row_bytes); \
    } \
} while(0)

#define WMMA_TILE_CASE_WT21(BM_V, BN_V) \
    if (need_bc) WMMA_LAUNCH_WT21(BM_V, BN_V, true); \
    else         WMMA_LAUNCH_WT21(BM_V, BN_V, false)

#define WMMA_LAUNCH_WT24(BM_V, BN_V, BK_V, WAVES_V, BC_V) do { \
    constexpr int WM_ = BM_V / (2 * 16); \
    constexpr int WN_ = BN_V / (4 * 16); \
    constexpr int THR_ = WM_ * WN_ * 32; \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V), \
               static_cast<unsigned>((M + BM_V - 1) / BM_V)); \
    dim3 block_(THR_); \
    if (has_zp) { \
        hipLaunchKernelGGL( \
            HIP_KERNEL_NAME(MatMulNBitsWMMA_ZP<BM_V, BN_V, 2, 4, WAVES_V, BC_V, BK_V>), \
            grid_, block_, 0, stream, \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n, \
            b_row_bytes); \
    } else { \
        hipLaunchKernelGGL( \
            HIP_KERNEL_NAME(MatMulNBitsWMMA_NoZP<BM_V, BN_V, 2, 4, WAVES_V, BC_V, BK_V>), \
            grid_, block_, 0, stream, \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n, \
            b_row_bytes); \
    } \
} while(0)

#define WMMA_TILE_CASE_WT24(BM_V, BN_V, BK_V, WAVES_V) \
    if (need_bc) WMMA_LAUNCH_WT24(BM_V, BN_V, BK_V, WAVES_V, true); \
    else         WMMA_LAUNCH_WT24(BM_V, BN_V, BK_V, WAVES_V, false)

#define WMMA_LAUNCH_WT44(BM_V, BN_V, BK_V, BC_V) do { \
    constexpr int WM_ = BM_V / (4 * 16); \
    constexpr int WN_ = BN_V / (4 * 16); \
    constexpr int THR_ = WM_ * WN_ * 32; \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V), \
               static_cast<unsigned>((M + BM_V - 1) / BM_V)); \
    dim3 block_(THR_); \
    if (has_zp) { \
        hipLaunchKernelGGL( \
            HIP_KERNEL_NAME(MatMulNBitsWMMA_ZP<BM_V, BN_V, 4, 4, 8, BC_V, BK_V>), \
            grid_, block_, 0, stream, \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n, \
            b_row_bytes); \
    } else { \
        hipLaunchKernelGGL( \
            HIP_KERNEL_NAME(MatMulNBitsWMMA_NoZP<BM_V, BN_V, 4, 4, 8, BC_V, BK_V>), \
            grid_, block_, 0, stream, \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n, \
            b_row_bytes); \
    } \
} while(0)

#define WMMA_TILE_CASE_WT44(BM_V, BN_V, BK_V) \
    if (need_bc) WMMA_LAUNCH_WT44(BM_V, BN_V, BK_V, true); \
    else         WMMA_LAUNCH_WT44(BM_V, BN_V, BK_V, false)

    // The WT_N=4 forms carry BK as a template argument, so each (tile, BK) pair
    // needs its own case. Matching on wmmaBk() rather than assuming 32 keeps a
    // future table entry with a different BK from silently launching the wrong
    // instantiation.
    const int c_bk = wmmaBk(c);
    if      (c.wt_m == 4 && c.wt_n == 4 && c.bm == 128 && c.bn == 128 && c_bk == 32)
                                              WMMA_TILE_CASE_WT44(128, 128, 32);
    // The 256-thread 128x128 WT2x4 tile asks for 6 waves: its 40 KB of LDS
    // allows no more than 6 per SIMD anyway, and 6 is a 160-VGPR budget on a
    // 1024-VGPR target. With the nominal 8 the compiler fell back to the LDS
    // limit and took 161 VGPRs under ROCm 7.16 (160 under 7.14), which on the
    // 1024-VGPR hardware (gfx1150 / gfx1152) is one SIMD wave and one
    // workgroup per WGP less: 1.07-1.25x slower on their LUT points. It fits
    // 160 with no scratch (156-160 VGPRs, both compilers) since the epilogue
    // builds one C row pointer per tile; before that, 7.16 spilled 36 B/lane
    // here. The 512-thread 128x256 tile stays at 8 (see its comment in
    // matmul_nbits_wmma_core.h).
    else if (c.wt_m == 2 && c.wt_n == 4 && c.bm == 128 && c.bn == 128 && c_bk == 32)
                                              WMMA_TILE_CASE_WT24(128, 128, 32, 6);
    else if (c.wt_m == 2 && c.wt_n == 4 && c.bm == 128 && c.bn == 256 && c_bk == 32)
                                              WMMA_TILE_CASE_WT24(128, 256, 32, 8);
    else if (c.wt_m == 4 && c.bm == 256 && c.bn == 128)
                                              WMMA_TILE_CASE_WT4(256, 128);
    else if (c.wt_n == 1 && c.bm == 128 && c.bn == 32)
                                              WMMA_TILE_CASE_WT21(128, 32);
    else if (c.wt_n == 1 && c.bm ==  64 && c.bn == 32)
                                              WMMA_TILE_CASE_WT21( 64, 32);
    else if (c.bm ==  64 && c.bn ==  64) WMMA_TILE_CASE( 64,  64);
    else if (c.bm ==  64 && c.bn == 128) WMMA_TILE_CASE( 64, 128);
    else if (c.bm == 128 && c.bn ==  64) WMMA_TILE_CASE(128,  64);
    else if (c.bm == 128 && c.bn == 256) WMMA_TILE_CASE(128, 256);
    else                                  WMMA_TILE_CASE(128, 128);

#undef WMMA_TILE_CASE_WT44
#undef WMMA_LAUNCH_WT44
#undef WMMA_TILE_CASE_WT24
#undef WMMA_LAUNCH_WT24
#undef WMMA_TILE_CASE_WT21
#undef WMMA_LAUNCH_WT21
#undef WMMA_TILE_CASE_WT4
#undef WMMA_LAUNCH_WT4
#undef WMMA_TILE_CASE
#undef WMMA_LAUNCH
}

// Clears the error of a failed allocation; callers check the return value.
template <typename T>
static hipError_t scratchMalloc(T** ptr, size_t bytes) {
    hipError_t err = hipMalloc(reinterpret_cast<void**>(ptr), bytes);
    if (err != hipSuccess) {
        (void)hipGetLastError();
        *ptr = nullptr;
    }
    return err;
}

// Grows a cached scratch buffer to `need` elements. Null when the device is
// full; the buffer is then empty, so the next call tries again.
template <typename T>
static T* ensureScratch(T*& buf, size_t& elems, size_t need,
                        hipError_t* status = nullptr) {
    if (status) *status = hipSuccess;
    if (buf && elems >= need) return buf;
    if (buf) hipFree(buf);
    elems = 0;
    const hipError_t err = scratchMalloc(&buf, need * sizeof(T));
    if (status) *status = err;
    if (err != hipSuccess) return nullptr;
    elems = need;
    return buf;
}

// Cached temp buffer for dequant+GEMM path
static _Float16* g_dq_buf = nullptr;
static size_t    g_dq_buf_elems = 0;

static _Float16* ensureDqBuffer(int N, int K,
                                const HipMatmulNbitsWorkspace* workspace,
                                bool required) {
    const size_t elems = static_cast<size_t>(N) * K;
    if (workspace) {
        return static_cast<_Float16*>(workspace->acquire(
            workspace->context, elems * sizeof(_Float16), required));
    }
    return ensureScratch(g_dq_buf, g_dq_buf_elems, elems);
}

/* -----------------------------------------------------------------------
 * GPU 2-D FP16 transpose + scratch buffer helpers
 *
 * transpose2d_fp16_kernel: transposes a [rows x cols] row-major matrix
 * into a [cols x rows] row-major matrix (equivalent to col-major view).
 * Used to convert row-major ONNX tensors to the col-major layout that
 * WMMA / GEMV kernels expect, and to convert results back.
 * ----------------------------------------------------------------------- */

__global__ void transpose2d_fp16_kernel(
    const _Float16* __restrict__ src,
    _Float16* __restrict__ dst,
    int rows, int cols)
{
    constexpr int TILE = 32;
    __shared__ _Float16 tile[TILE][TILE + 1];

    int bx = blockIdx.x * TILE;
    int by = blockIdx.y * TILE;

    int x = bx + threadIdx.x;
    int y = by + threadIdx.y;

    for (int j = 0; j < TILE; j += blockDim.y) {
        int yy = y + j;
        if (x < cols && yy < rows)
            tile[threadIdx.y + j][threadIdx.x] = src[yy * cols + x];
    }
    __syncthreads();

    x = by + threadIdx.x;
    y = bx + threadIdx.y;
    for (int j = 0; j < TILE; j += blockDim.y) {
        int yy = y + j;
        if (x < rows && yy < cols)
            dst[yy * rows + x] = tile[threadIdx.x][threadIdx.y + j];
    }
}

static void launchTranspose2DFp16(hipStream_t stream,
                                  const void* src, void* dst,
                                  int rows, int cols)
{
    constexpr int TILE = 32;
    dim3 block(TILE, 8);
    dim3 grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
    hipLaunchKernelGGL(transpose2d_fp16_kernel, grid, block, 0, stream,
                       static_cast<const _Float16*>(src),
                       static_cast<_Float16*>(dst),
                       rows, cols);
}

static _Float16* g_a_col_buf = nullptr;
static size_t    g_a_col_buf_elems = 0;

static _Float16* ensureAColBuffer(int M, int K) {
    return ensureScratch(g_a_col_buf, g_a_col_buf_elems,
                         static_cast<size_t>(M) * K);
}

// Zero-padded activation copy for the K%32!=0 int4 WMMA path (see the dispatch
// site). Sized [M, K_pad]; the caller writes the real [M, K] columns and zeroes
// the tail every call, so the buffer may be reused across shapes with different
// K_pad without stale tail data leaking into the padded reduction steps.
static _Float16* g_a_pad_buf = nullptr;
static size_t    g_a_pad_buf_elems = 0;

static _Float16* ensureAPadBuffer(int M, int K_pad) {
    return ensureScratch(g_a_pad_buf, g_a_pad_buf_elems,
                         static_cast<size_t>(M) * K_pad);
}

static _Float16* g_out_col_buf = nullptr;
static size_t    g_out_col_buf_elems = 0;

static _Float16* ensureOutColBuffer(int M, int N) {
    return ensureScratch(g_out_col_buf, g_out_col_buf_elems,
                         static_cast<size_t>(M) * N);
}

// Set by the offline sweep driver (hip_matmul_nbits_u4_wmma_sweep_extended)
// to measure the extended entries on a device whose table does not name them.
static std::atomic<bool> g_wmma_sweep_extended{false};

// HIPDNN_MATMUL_SWEEP_EXTENDED=1 does the same from the runtime sweep (online
// mode or a LUT miss), so a device can be measured in the product binary.
// Latched on first read, off the dispatch path.
static bool wmmaSweepExtendedEnv() {
    static const bool on = [] {
        const char* env = getenv("HIPDNN_MATMUL_SWEEP_EXTENDED");
        return env && env[0] && std::strcmp(env, "0") != 0;
    }();
    return on;
}

/* b_row_bytes = 0 means the arrival stride, num_groups_k * (group_size/2).
 *
 * A non-zero stride has to be measured with rather than assumed away: a
 * power-of-two stride makes small tiles look up to 8x worse than they are
 * (64x64 at N=5120 K=4096: 1575 us unpadded against 193 us padded), so a table
 * tuned at one stride ranks the tiles wrongly for the other. Tuning at the
 * stride that will actually be used is the whole point of threading it here. */
static int tuneWmmaConfig(
    hipStream_t stream,
    int M, int N, int K,
    const _Float16* A, int lda,
    const unsigned char* B,
    const _Float16* scales, const _Float16* zeros,
    int gs, int ngk,
    _Float16* C, int ldc, bool has_zp, int b_row_bytes, const HipMatmulNbitsWorkspace* workspace)
{
    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0);
    hipEventCreate(&ev1);

    _Float16* dq_buf = b_row_bytes == 0
        ? ensureDqBuffer(N, K, workspace, /*required=*/false) : nullptr;

    float best_ms = 1e30f;
    int   best_id = wmmaFallbackConfig(N, K, gs);
    constexpr int WARMUP = 2;
    constexpr int ITERS  = 5;
    constexpr int kFloorIters = 15;  // extra iters for sub-0.1ms configs

    // Same predicate as the LUT validator: skip a tile that cannot launch at
    // this query (BK vs K, padded stride, dequant grid.y). Measuring it would
    // crown a winner the production path cannot serve. Extended entries are
    // timed only on a device whose LUT names them, i.e. one they were measured
    // on, or when the sweep driver measures them; elsewhere the runtime sweep
    // keeps the original table.
    const bool ext_ok = matmul_lut::extendedConfigsMeasured() ||
                        g_wmma_sweep_extended.load(std::memory_order_relaxed) ||
                        wmmaSweepExtendedEnv();
    auto candidate = [&](int cid) {
        const WmmaConfig& cfg = kWmmaConfigs[cid];
        return wmmaConfigLaunchable(cfg, M, N, K, gs, b_row_bytes) &&
               !(cfg.ext && !ext_ok) && (cfg.fused || dq_buf);
    };

    /* The offline LUT sweep ranks configs by the timings logged here, so this
     * is the measurement the tables are only as good as. Same standard as the
     * GEMV and u3 / u2 WMMA tuners: settle the clock once, then give every
     * config the peak (min) of ITERS isolated launches at that clock. A
     * back-to-back average with one warmup launch timed the early configs
     * boosted and the late ones throttled. */
    int settle_id = -1;
    for (int cid = 0; cid < kNumWmmaConfigs && settle_id < 0; cid++)
        if (candidate(cid)) settle_id = cid;
    if (settle_id >= 0)
        settleClock(ev0, ev1, stream, [&]{
            launchWmmaConfig(settle_id, stream, M, N, K, A, lda, B,
                             scales, zeros, gs, ngk, C, ldc, has_zp, dq_buf,
                             b_row_bytes);
        });

    for (int cid = 0; cid < kNumWmmaConfigs; cid++) {
        if (!candidate(cid)) continue;

        const float cfg_ms = timeConfigPeak(ev0, ev1, stream, WARMUP, ITERS,
                                            kFloorIters, 0.1f, nullptr, [&]{
            launchWmmaConfig(cid, stream, M, N, K, A, lda, B,
                             scales, zeros, gs, ngk, C, ldc, has_zp, dq_buf,
                             b_row_bytes);
        });

        // Drain sticky launch errors per candidate. A losing config that fails
        // to launch (e.g. invalid block/shared-mem on this shape) would
        // otherwise leave hipGetLastError set; the production launch of the
        // winner then looks like it failed even when it succeeded (lm_head
        // N=128256 on gfx1201). Skip the failed candidate so it cannot win.
        hipError_t launch_err = hipGetLastError();
        if (launch_err != hipSuccess) {
            MATMUL_NBITS_AUTOTUNE_LOG(
                "[custom_kernels]   wmma config[%2d] SKIP launch failed: %s\n",
                cid, hipGetErrorString(launch_err));
            continue;
        }

        MATMUL_NBITS_AUTOTUNE_LOG(
            "[custom_kernels]   wmma config[%2d] %s bm=%3d bn=%3d sw=%d "
            "wt=%dx%d bk=%2d ext=%d var=%d : %.4f ms\n",
            cid, kWmmaConfigs[cid].fused ? "fused " : "dq+gem",
            kWmmaConfigs[cid].bm, kWmmaConfigs[cid].bn,
            kWmmaConfigs[cid].swizzle_n, kWmmaConfigs[cid].wt_m,
            kWmmaConfigs[cid].wt_n, wmmaBk(kWmmaConfigs[cid]),
            kWmmaConfigs[cid].ext ? 1 : 0, kWmmaConfigs[cid].variant, cfg_ms);

        if (cfg_ms < best_ms) {
            best_ms = cfg_ms;
            best_id = cid;
        }
    }

    hipEventDestroy(ev0);
    hipEventDestroy(ev1);

    // The full tile geometry is logged, not just the config index, so an
    // offline consumer can record what won without depending on this table's
    // ordering -- indices shift whenever the table is edited.
    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] WMMA autotune: M=%d N=%d K=%d gs=%d zp=%s -> "
        "best config[%d] %s bm=%d bn=%d sw=%d wt=%dx%d bk=%d ext=%d var=%d "
        "(%.4f ms/iter)\n",
        M, N, K, gs, has_zp ? "yes" : "no",
        best_id, kWmmaConfigs[best_id].fused ? "fused" : "dq+gemm",
        kWmmaConfigs[best_id].bm, kWmmaConfigs[best_id].bn,
        kWmmaConfigs[best_id].swizzle_n, kWmmaConfigs[best_id].wt_m,
        kWmmaConfigs[best_id].wt_n, wmmaBk(kWmmaConfigs[best_id]),
        kWmmaConfigs[best_id].ext ? 1 : 0, kWmmaConfigs[best_id].variant,
        best_ms);

    return best_id;
}

static std::unordered_map<std::string, int> wmma_cache;
static std::mutex wmma_tune_mutex;

/* The stride is part of the key because it changes the answer, not just the
 * timing: the winner at the arrival stride is the most alias-tolerant tile,
 * which is a different tile from the fastest one at a padded stride (at
 * N=5120 K=4096, cfg11 -> cfg3). Appended only when padding is in use, so
 * entries written by earlier builds for the arrival stride still hit. */
static std::string wmmaCacheKey(int M, int N, int K, int gs, bool has_zp,
                                int b_row_bytes = 0) {
    std::string key = std::to_string(M) + "_" + std::to_string(N) + "_" +
                      std::to_string(K) + "_" + std::to_string(gs) + "_" +
                      (has_zp ? "1" : "0");
    if (b_row_bytes != 0) key += "_p" + std::to_string(b_row_bytes);
    return key;
}

// HIPDNN_MATMUL_NBITS_WMMA_CFG pins one entry of kWmmaConfigs and skips the
// autotune entirely. Profilers that place their capture window by raw dispatch
// index need this: the tuner's few hundred candidate dispatches would otherwise
// shift every later index, and the window would land on a different kernel
// without reporting an error. Unset or out of range keeps the autotuner.
static int forcedWmmaConfig() {
    static const int forced = [] {
        const char* v = nullptr;
#ifdef _WIN32
        char* dup = nullptr;
        size_t len = 0;
        if (_dupenv_s(&dup, &len, "HIPDNN_MATMUL_NBITS_WMMA_CFG") != 0)
            return -1;
        v = dup;
#else
        v = getenv("HIPDNN_MATMUL_NBITS_WMMA_CFG");
#endif
        int id = -1;
        if (v && v[0] != '\0') id = atoi(v);
#ifdef _WIN32
        free(dup);
#endif
        if (id < 0 || id >= kNumWmmaConfigs) return -1;
        return id;
    }();
    return forced;
}

static int getOrTuneWmmaConfig(
    hipStream_t stream,
    int M, int N, int K,
    const _Float16* A, int lda,
    const unsigned char* B,
    const _Float16* scales, const _Float16* zeros,
    int gs, int ngk,
    _Float16* C, int ldc, bool has_zp, int b_row_bytes = 0,
    const HipMatmulNbitsWorkspace* workspace = nullptr)
{
    const int forced = forcedWmmaConfig();
    // A forced config at a padded stride must still read B directly; the
    // dequant pass behind a !fused config has no stride argument.
    if (forced >= 0 && wmmaConfigApplies(kWmmaConfigs[forced], N, gs) &&
        (b_row_bytes == 0 || kWmmaConfigs[forced].fused))
        return forced;

    std::string key = wmmaCacheKey(M, N, K, gs, has_zp, b_row_bytes);

    std::lock_guard<std::mutex> lock(wmma_tune_mutex);

    auto it = wmma_cache.find(key);
    if (it != wmma_cache.end())
        return it->second;

    // Map miss: the offline table before the sweep. The stride is part of the
    // LUT key for the same reason it is part of the cache key -- a padded
    // buffer has a different winner.
    const int lut = matmulNbitsLutWmmaConfig(M, N, K, gs, has_zp, b_row_bytes);
    if (lut >= 0) {
        wmma_cache[key] = lut;
        return lut;
    }

    int best = tuneWmmaConfig(stream, M, N, K, A, lda, B,
                               scales, zeros, gs, ngk, C, ldc, has_zp,
                               b_row_bytes, workspace);
    wmma_cache[key] = best;

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] WMMA cache: stored key=\"%s\" -> config[%d] "
        "(cache size=%zu)\n",
        key.c_str(), best, wmma_cache.size());

    return best;
}

/* -----------------------------------------------------------------------
 * Section 2b-tier: WMMA-vs-GEMV tier selection for int4, by measurement
 *
 * Both tiers compute the same row-major output from the same inputs for any
 * M >= 2, so which one to use is purely a timing question -- and a fixed M
 * cutoff answers it with a guess that is wrong in both directions. Measured
 * crossovers on gfx1151 (int4, block 32), GEMV vs WMMA at equal M:
 *
 *   shape                    weight   GEMV wins   WMMA wins   crossover
 *   lm_head   4096x151936    311 MB   M <= 4      M >= 5      5
 *   mlp_down  12288x4096      25 MB   M <= 16     M >= 24     ~17
 *   attn_qkv  4096x4096        8 MB   M <= 16     M >= 24     ~22
 *   mlp_gate  4096x12288      25 MB   M <= 24     M >= 32     ~28
 *
 * The old fixed cutoff of 8 was too high for lm_head (WMMA is 1.39x faster at
 * M=7, which it never got to run) and far too low for the other three (GEMV is
 * 1.7-2.2x faster at M=8, which it was no longer allowed to run).
 *
 * The spread has a cause: GEMV re-reads the whole packed weight once per output
 * row, so its cost is M * W / B_eff, and B_eff depends on whether W fits the
 * last-level cache. lm_head at 311 MB cannot, so every row pays a full DRAM
 * pass (measured ~200 GB/s aggregate, ~79% of the 256 GB/s bus, flat in M). The
 * 8-25 MB shapes do fit, and their aggregate re-read rate measures 300-410 GB/s
 * -- above bus peak, i.e. served from cache -- so extra rows are nearly free and
 * GEMV stays ahead much longer. WMMA reads the weight once but computes a whole
 * row-tile whatever M is, giving it a per-shape fixed floor.
 *
 * That is enough to explain the ordering but not to predict it: mlp_gate and
 * mlp_down are both 25 MB yet cross at 28 and 17, because WMMA's floor also
 * depends on how much N-parallelism the grid has. So this does not become a
 * formula. It becomes a measurement, cached per shape like every other tuning
 * decision in this file.
 *
 * Which is why it is not what runs by default. A measurement here is a runtime
 * sweep with no offline-LUT row behind it, so normal execution would pay one
 * on the first call of every new shape. The table above is instead the
 * evidence for the single cutoff that lookup mode uses: 8 is the value that
 * costs least across these four shapes, and the gpt-oss-20b A/B at
 * kWmmaMinMDefault records what choosing it is worth. Online mode
 * (HIPDNN_MATMUL_AUTOTUNE_MODE=online) runs the measurement, which is how the
 * crossovers above were produced and how the cutoff gets re-checked on a new
 * part; HIPDNN_EP_MATMUL_TIER_TUNE=1 opts a single lookup-mode process in.
 * ----------------------------------------------------------------------- */

// Wall time of one launch, isolated by a stream sync.
//
// WHY isolate: timing a burst of back-to-back launches and dividing lets each
// launch's tail overlap the next one's head, which flatters exactly the
// low-occupancy candidates this decision has to discriminate between. Measured
// on a 4096x151936 lm_head at M=4, burst timing reported 5.5 ms/iter for a
// configuration that costs 14.7 ms per step in a real decode loop -- a 2.7x
// error, and more than enough to invert a tier choice. A decode step waits for
// its own result, so the tuner has to as well.
static float timeLaunchIsolated(hipEvent_t ev0, hipEvent_t ev1,
                                hipStream_t stream,
                                const std::function<void()>& launch) {
    hipEventRecord(ev0, stream);
    launch();
    hipEventRecord(ev1, stream);
    hipEventSynchronize(ev1);
    float ms = 0.0f;
    hipEventElapsedTime(&ms, ev0, ev1);
    return ms;
}

static std::unordered_map<std::string, int> tier_cache;
static std::mutex tier_tune_mutex;

// Rounds of (WMMA, GEMV). Even rounds run WMMA first, odd rounds GEMV first,
// so neither family is systematically the one that pays for a cold cache or
// for a clock that has not finished ramping. Four is enough for a median of
// two per family without making the probe itself expensive on a 311 MB shape.
static constexpr int kTierRounds = 4;

// Returns true if WMMA should serve this shape, false for the col-major GEMV.
// Times both once per (M,N,K,gs,zp,bias) and remembers the answer.
//
// The key carries has_bias because the two families add the bias differently:
// GEMV folds it into the kernel, while WMMA applies it in a separate pass
// afterwards. That is a whole extra launch plus an [M,N] read-modify-write on
// one side only, so a biased call and a bias-free call of the same shape can
// have different winners and must not share a cache entry.
//
// The calls return a hipError_t. A family that fails any of them (its scratch
// did not fit) times as the empty interval it left, so it is excluded rather
// than ranked. When both fail, nothing is cached and `fallback_wmma` decides.
static bool preferWmmaTier(hipStream_t stream,
                           int M, int N, int K, int gs, bool has_zp,
                           bool has_bias, bool fallback_wmma,
                           const std::function<int()>& wmma_call,
                           const std::function<int()>& gemv_call) {
    std::string key =
        wmmaCacheKey(M, N, K, gs, has_zp) + (has_bias ? "_b1" : "_b0");

    std::lock_guard<std::mutex> lock(tier_tune_mutex);

    auto it = tier_cache.find(key);
    if (it != tier_cache.end())
        return it->second != 0;

    bool wmma_ok = true, gemv_ok = true;
    const std::function<void()> wmma_launch = [&] {
        wmma_ok = wmma_call() == 0 && wmma_ok;
    };
    const std::function<void()> gemv_launch = [&] {
        gemv_ok = gemv_call() == 0 && gemv_ok;
    };

    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0);
    hipEventCreate(&ev1);

    // 1. Resolve each family's own config before timing anything. Both
    //    callbacks run a getOrTune* on their first call, so without this the
    //    first launch of each would carry that family's config sweep -- and the
    //    two sweeps differ in length, so the family measured second would be
    //    the one timed on a hotter, more throttled part. After these two calls
    //    every launch below is a fixed-config launch.
    wmma_launch();
    gemv_launch();
    hipStreamSynchronize(stream);

    // 2. Settle the clock on both families together, so the plateau is reached
    //    under the mix that is about to be measured rather than under one side
    //    of it. This APU boosts cold and throttles under sustained load; a
    //    comparison started before the plateau measures the ramp.
    settleClock(ev0, ev1, stream, [&]{
        wmma_launch();
        gemv_launch();
    });

    // 3. Interleaved, order-reversed rounds.
    float wmma_s[kTierRounds], gemv_s[kTierRounds];
    for (int r = 0; r < kTierRounds; r++) {
        if ((r & 1) == 0) {
            wmma_s[r] = timeLaunchIsolated(ev0, ev1, stream, wmma_launch);
            gemv_s[r] = timeLaunchIsolated(ev0, ev1, stream, gemv_launch);
        } else {
            gemv_s[r] = timeLaunchIsolated(ev0, ev1, stream, gemv_launch);
            wmma_s[r] = timeLaunchIsolated(ev0, ev1, stream, wmma_launch);
        }
    }

    hipEventDestroy(ev0);
    hipEventDestroy(ev1);

    // Median, not min: min rewards a lucky round that found the weight already
    // resident, which is not what a steady decode loop sees. A sample <= 0 is
    // Windows HIP event-timer noise rather than a duration, and is pushed to
    // the top of the sort so it cannot become the median of a real one.
    auto median = [](float* s) {
        for (int i = 0; i < kTierRounds; i++)
            if (!(s[i] > 0.0f)) s[i] = 1e30f;
        std::sort(s, s + kTierRounds);
        return s[kTierRounds / 2];
    };
    const float wmma_ms = median(wmma_s);
    const float gemv_ms = median(gemv_s);

    if (!wmma_ok && !gemv_ok) {
        fprintf(stderr,
                "[custom_kernels] tier autotune: M=%d N=%d K=%d: both families "
                "failed; not caching a choice\n",
                M, N, K);
        return fallback_wmma;
    }

    // Ties go to WMMA: it is the path whose cost stays flat as M grows, so it
    // is the safer side of a coin flip if M rises later in the same shape.
    bool wmma = wmma_ok && (!gemv_ok || wmma_ms <= gemv_ms);
    if (!wmma_ok || !gemv_ok)
        fprintf(stderr,
                "[custom_kernels] tier autotune: M=%d N=%d K=%d: %s failed "
                "(out of device memory?); caching %s for this shape\n",
                M, N, K, wmma_ok ? "GEMV" : "WMMA", wmma ? "WMMA" : "GEMV");
    tier_cache[key] = wmma ? 1 : 0;

    CUSTOM_KERNELS_DEBUG_LOG(
        "[custom_kernels] tier autotune: M=%d N=%d K=%d gs=%d zp=%s bias=%s -> "
        "%s (wmma %.4f ms vs gemv %.4f ms, median of %d interleaved rounds)\n",
        M, N, K, gs, has_zp ? "yes" : "no", has_bias ? "yes" : "no",
        wmma ? "WMMA" : "GEMV", wmma_ms, gemv_ms, kTierRounds);

    return wmma;
}

/* =======================================================================
 * Section 2b-padrow: row-stride padding for the fused int4 WMMA path
 *
 * The arrival row stride is num_groups_k * (group_size/2) bytes, which is K/2
 * whenever group_size divides K -- so a power-of-two K gives a power-of-two
 * stride. A 128-column tile then reads 128 rows that are an exact power-of-two
 * multiple of the 128-byte cache line apart, so they land in a handful of the
 * 64 cache sets and evict each other even though the 2 KB working set fits in
 * L1 easily. Adding one line to the stride makes it an odd number of lines and
 * spreads the rows over every set.
 *
 * Nothing is reordered, so the padded buffer is readable by any tile and the
 * autotuner stays free -- which is what separates this from a repack.
 * ======================================================================= */

/* Copies B into a buffer whose row stride is padded by one cache line, leaving
 * the within-row layout untouched. One thread per 16 bytes of a row. */
__global__ void u4_prepack_padrow_kernel(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    int N, int row_bytes, int pad_bytes)
{
    const int chunk = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int n = static_cast<int>(blockIdx.y);
    const int chunks = (row_bytes + 15) / 16;
    if (n >= N || chunk >= chunks) return;

    const size_t off = static_cast<size_t>(chunk) * 16;
    const unsigned char* in = src + static_cast<size_t>(n) * row_bytes + off;
    unsigned char* out =
        dst + static_cast<size_t>(n) * (row_bytes + pad_bytes) + off;
    const int bytes = (off + 16 <= static_cast<size_t>(row_bytes))
                          ? 16 : (row_bytes - static_cast<int>(off));
    if (bytes == 16)
        *reinterpret_cast<u32x4*>(out) = *reinterpret_cast<const u32x4*>(in);
    else
        for (int i = 0; i < bytes; i++) out[i] = in[i];
}

// One cache line. Enough to take the stride off a power of two, and the
// smallest amount that does: the pathology is the line-granular set index.
static constexpr int kU4PadRowBytes = 128;

// Row-padded B keeps the arrival layout, so its size is just the padded rows.
extern "C" size_t hip_matmul_nbits_u4_padrow_bytes(int N, int K) {
    return static_cast<size_t>(N) * ((K / 2) + kU4PadRowBytes);
}

/* Callers are gated on group_size dividing K (see the host wrapper), so the
 * arrival stride num_groups_k*(group_size/2) equals K/2 here and the copy can
 * take the shape without the quant geometry. */
extern "C" int hip_matmul_nbits_u4_prepack_padrow(
    void* stream, const void* B, void* dst, int N, int K)
{
    const int row_bytes = K / 2;
    constexpr int BLK = 256;
    const int chunks = (row_bytes + 15) / 16;
    hipLaunchKernelGGL(
        u4_prepack_padrow_kernel,
        dim3(static_cast<unsigned>((chunks + BLK - 1) / BLK),
             static_cast<unsigned>(N)),
        dim3(BLK), 0, static_cast<hipStream_t>(stream),
        static_cast<const unsigned char*>(B), static_cast<unsigned char*>(dst),
        N, row_bytes, kU4PadRowBytes);
    return static_cast<int>(hipGetLastError());
}

/* Fused int4 WMMA prefill against a B whose row stride may be padded.
 *
 * cfg < 0 autotunes, and because the stride is passed through to the tuning
 * launches and into the cache key, the winner is chosen for the layout that
 * will actually be used. Returns -1 when no fused config can serve the shape,
 * which lets the caller fall back to the arrival-layout path. */
extern "C" int hip_matmul_nbits_u4_wmma_stride(
    void* stream, int cfg, int M, int N, int K, int group_size,
    const void* A, int lda, const void* B, const void* scales,
    const void* zeros, void* C, int ldc, int b_row_bytes)
{
    const int ngk = (K + group_size - 1) / group_size;
    const bool has_zp = (zeros != nullptr);
    auto s  = static_cast<hipStream_t>(stream);
    auto ap = static_cast<const _Float16*>(A);
    auto bp = static_cast<const unsigned char*>(B);
    auto sp = static_cast<const _Float16*>(scales);
    auto zp = static_cast<const _Float16*>(zeros);
    auto cp = static_cast<_Float16*>(C);

    int id = cfg;
    if (id < 0 || id >= kNumWmmaConfigs ||
        !wmmaConfigApplies(kWmmaConfigs[id], N, group_size))
        id = getOrTuneWmmaConfig(s, M, N, K, ap, lda, bp, sp, zp, group_size,
                                 ngk, cp, ldc, has_zp, b_row_bytes);

    // Only fused configs read B directly; a separate-dequant config would need
    // the dequant pass taught about the stride too.
    if (!kWmmaConfigs[id].fused) return -1;

    launchWmmaConfig(id, s, M, N, K, ap, lda, bp, sp, zp, group_size, ngk, cp,
                     ldc, has_zp, nullptr, b_row_bytes);
    return static_cast<int>(hipGetLastError());
}

extern "C" int hip_matmul_nbits_u4_wmma_config_count() {
    return kNumWmmaConfigs;
}

extern "C" int hip_matmul_nbits_u4_wmma_config_desc(
    int cfg, HipMatmulNBitsWmmaConfigDesc* out)
{
    if (cfg < 0 || cfg >= kNumWmmaConfigs || !out) return -1;
    const WmmaConfig& c = kWmmaConfigs[cfg];
    out->bm = c.bm;
    out->bn = c.bn;
    out->wt_m = c.wt_m;
    out->wt_n = c.wt_n;
    out->bk = wmmaBk(c);
    out->swizzle_n = c.swizzle_n;
    out->fused = c.fused ? 1 : 0;
    out->ext = c.ext ? 1 : 0;
    out->variant = c.variant;
    return 0;
}

extern "C" int hip_matmul_nbits_u4_wmma_ext_device() {
    return wmmaExtDevice() ? 1 : 0;
}

extern "C" void hip_matmul_nbits_u4_wmma_sweep_extended(int enable) {
    g_wmma_sweep_extended.store(enable != 0, std::memory_order_relaxed);
}

extern "C" int hip_matmul_nbits_u4_wmma_run_config(
    void* stream, int cfg, int M, int N, int K, int group_size,
    const void* A, int lda, const void* B, const void* scales,
    const void* zeros, void* C, int ldc, int b_row_bytes)
{
    if (cfg < 0 || cfg >= kNumWmmaConfigs || group_size <= 0) return -2;
    // Forced launches serve the extended-entry test and offline measurement,
    // both gfx1151 and gfx1201 only. Elsewhere, including devices whose WMMA
    // kernels compile to a trap (CDNA, gfx10), it launches nothing.
    if (!wmmaExtDevice()) return -2;
    const WmmaConfig& c = kWmmaConfigs[cfg];
    if (!c.fused || !wmmaConfigSupported(c, N, K, group_size)) return -2;
    (void)hipGetLastError();
    launchWmmaConfig(cfg, static_cast<hipStream_t>(stream), M, N, K,
                     static_cast<const _Float16*>(A), lda,
                     static_cast<const unsigned char*>(B),
                     static_cast<const _Float16*>(scales),
                     static_cast<const _Float16*>(zeros), group_size,
                     (K + group_size - 1) / group_size, static_cast<_Float16*>(C),
                     ldc, zeros != nullptr, nullptr, b_row_bytes);
    return static_cast<int>(hipGetLastError());
}

// One reusable scratch for the padded-row-stride B copy, shared across every
// MatMulNBits layer. The padded buffer is only live for the duration of one
// layer's prefill -- it is a WMMA input, not persistent state -- and layers run
// in order on the stream, so a single grow-to-max buffer (like g_dq_buf above)
// replaces the former per-weight persistent cache that kept a full padded copy
// of every weight matrix alive for the whole session.
//
// EXTRA GPU MEMORY (the only allocation this feature adds):
//   bytes = max over padrow-eligible layers of  N * (K/2 + kU4PadRowBytes)
// It is a MAX over layers, not a sum: the scratch grows to the largest single
// layer it ever sees, then is reused (overwritten) by every later layer, so the
// footprint does not scale with layer count and never grows during a run.
//   N, K here are the weight's out/in dims (independent of prompt length).
//   Padrow-eligible = fused int4 prefill with M>=16, K%32==0, gs|K, shouldPadRow(K).
// Worked peaks (one loaded model at a time):
//   * Generation (lm_head runs at M=1, excluded): ~6 MB (small) up to ~115 MB
//     (DeepSeek-70B, N=28672 K=8192). Most 7-14B models are 15-70 MB.
//   * Full-sequence logits (e.g. PPL eval) pulls the vocab layer in at M>=16;
//     it then dominates at N_vocab*(K/2+128) ~= 0.5 GB (e.g. DeepSeek/Qwen vocab).
// Contrast: the old per-weight cache held ~all padrow weights at once (the SUM),
// e.g. +32 GB on DeepSeek-70B; this bounds it to the single MAX layer above.
//
// Hard cap: a layer whose padded copy would exceed the cap falls back to the
// arrival layout instead of sizing the scratch to it, so a vocab/lm_head
// projection or any other extreme shape cannot balloon this buffer. padrow is a
// bandwidth optimization, so a capped-out layer only loses that speedup, never
// correctness. Override with HIPDNN_MATMUL_PADROW_MAX_MB (0 disables padrow
// entirely; unset = default).
//
// 256 MB is chosen from measured benefit-vs-size on gfx1151, not arbitrarily:
//   * Every real *dense* layer (N <= 32768) is <= ~115 MB padded (DeepSeek-70B
//     FFN N=28672 K=8192) and gets 1.1-2.2x from padrow -- clearly worth it.
//     256 MB covers them all with ~2x headroom.
//   * The only shapes above the cap are vocab/lm_head (N=128k-256k, ~0.5 GB
//     padded), which only reach M>=16 in full-sequence-logits paths (e.g. PPL,
//     or [batch,seq,vocab] exports). There padrow's benefit at realistic
//     prefill M is small -- ~1.02x (K=4096) to ~1.13x (K=8192) at M=512 -- so
//     spending ~0.5 GB on them is a poor trade; skipping them is deliberate.
// Machines that want a different balance (e.g. lots of memory + PPL-heavy) can
// raise the cap via the env var above.
static constexpr size_t kU4PadRowDefaultMaxBytes = 256ull * 1024 * 1024;

static size_t matmulNbitsPadRowMaxBytes() {
    static const size_t cap = []() -> size_t {
        std::string raw;   // cross-platform env read, as in matmulNbitsLutLookupEnabled
#ifdef _WIN32
        char* v = nullptr;
        size_t len = 0;
        if (_dupenv_s(&v, &len, "HIPDNN_MATMUL_PADROW_MAX_MB") == 0 && v) {
            raw = v;
            free(v);
        }
#else
        if (const char* v = getenv("HIPDNN_MATMUL_PADROW_MAX_MB")) raw = v;
#endif
        if (raw.empty()) return kU4PadRowDefaultMaxBytes;
        unsigned long long mb = std::strtoull(raw.c_str(), nullptr, 10);
        return static_cast<size_t>(mb) * 1024ull * 1024ull;  // 0 => padrow off
    }();
    return cap;
}

static unsigned char* g_bpad_buf   = nullptr;
static size_t         g_bpad_bytes = 0;

static unsigned char* ensureBPadBuffer(size_t bytes) {
    return ensureScratch(g_bpad_buf, g_bpad_bytes, bytes);
}

/* Fused int4 WMMA prefill against a row-padded B, repacking into the shared
 * scratch on each call. This bounds padded-B memory to one layer rather than a
 * persistent per-weight copy: the repack is a single strided copy (cheap next
 * to the prefill GEMM), and the config autotune/cache still keys on the padded
 * stride via hip_matmul_nbits_u4_wmma_stride. Returns -1 (caller falls back to
 * the arrival layout) on scratch/repack failure or when no fused config fits. */
extern "C" int hip_matmul_nbits_u4_wmma_padrow(
    void* stream, int cfg, int M, int N, int K, int group_size,
    const void* A, int lda, const void* B, const void* scales,
    const void* zeros, void* C, int ldc)
{
    const size_t need = hip_matmul_nbits_u4_padrow_bytes(N, K);
    // Too big to pad (vocab/lm_head or other extreme shape): fall back to the
    // arrival layout so the shared scratch never balloons past the cap.
    if (need > matmulNbitsPadRowMaxBytes()) return -1;
    unsigned char* dst = ensureBPadBuffer(need);
    if (!dst) return -1;
    if (hip_matmul_nbits_u4_prepack_padrow(stream, B, dst, N, K) != 0) return -1;
    const int b_row_bytes = (K / 2) + kU4PadRowBytes;
    return hip_matmul_nbits_u4_wmma_stride(stream, cfg, M, N, K, group_size, A,
                                           lda, dst, scales, zeros, C, ldc,
                                           b_row_bytes);
}

/* The 128x128 WT2x4 BK32 tile of the dense table (6 waves per EU, see
 * WMMA_TILE_CASE_WT24): WT_N = 4 gives one warp-column tile per branch, and
 * each block covers 128 rows x 32 hidden columns of the output.
 *
 * B is dequantized into the shared dq+GEMM buffer first, as the !fused configs
 * do. With K this small every 128-row band re-dequantizes its B tile in the
 * fused-dequant loop; the separate pass costs ~0.04 ms and saved ~0.8 ms of
 * ~6.6 ms at M=18397, H=2560, K=320 on gfx1151. */
extern "C" int hip_matmul_nbits_u4_hc_pre_mix(
    void* stream, int M, int hidden, int K, int group_size, const void* A,
    const void* B, const void* scales, const void* streams, void* output,
    float reduction_scale, void* dequant_scratch)
{
    constexpr int kBM = 128, kBN = 128, kWtM = 2, kWtN = 4, kBK = 32;
    constexpr int kThreads = GEMM_WG_SZ(kBM, kBN, kWtM, kWtN);
    const int N = kWtN * hidden;
    // dequant_u4_to_fp16 converts 8 nibbles of one quant group per thread and
    // indexes rows with grid.y.
    if (hipdnn_device_is_wave64() || M <= 0 || hidden <= 0 || K % kBK != 0 ||
        group_size <= 0 || group_size % 8 != 0 || N > dequantMaxGridY())
        return -1;
    _Float16* b_fp16 = static_cast<_Float16*>(dequant_scratch);
    if (!b_fp16) return -1;
    const int ngk = (K + group_size - 1) / group_size;
    const int h_per_block = kBN / kWtN;
    const dim3 grid(static_cast<unsigned>((hidden + h_per_block - 1) / h_per_block),
                    static_cast<unsigned>((M + kBM - 1) / kBM));
    const auto s = static_cast<hipStream_t>(stream);
    (void)hipGetLastError();
    launchDequant(s, static_cast<const unsigned char*>(B),
                  static_cast<const _Float16*>(scales), nullptr, b_fp16, N, K,
                  group_size, ngk);
    const hipError_t dequantStatus = hipGetLastError();
    if (dequantStatus != hipSuccess)
        return static_cast<int>(dequantStatus);
    hipLaunchKernelGGL(
        HIP_KERNEL_NAME(MatMulNBitsWMMA_HcPreMix<kBM, kBN, kWtM, kWtN, 6, kBK>),
        grid, dim3(kThreads), 0, s, M, hidden, K,
        static_cast<const _Float16*>(A), b_fp16,
        static_cast<const _Float16*>(streams), static_cast<_Float16*>(output),
        reduction_scale);
    return static_cast<int>(hipGetLastError());
}

/* =======================================================================
 * Section 2c: WMMA kernel for int8 weights (fused dequant)
 *
 * Mirrors GemmFp16U4Impl above, but specialized for the bits=8 layout:
 *   B      : uint8 [N, K]                       (one byte per weight)
 *   scales : fp16  [N, num_groups_k]
 *   zeros  : uint8 [N, num_groups_k]            (or NULL, default zp=128)
 *
 * The shared-memory tile pipeline, double buffering, register prefetch,
 * grid swizzle, and writeback are all identical to the int4 path. Two
 * differences:
 *
 *   1. B byte indexing: per-thread base is `b_n_g * K + b_k8` (each weight
 *      is a full byte, no nibble packing), and the K-step advance is
 *      `t` bytes (not `t/2`).
 *
 *   2. Per-thread B load is 8 bytes (uint2 = 64-bit) for 8 elements,
 *      versus 4 bytes (uint32_t) for 8 nibbles in int4. The
 *      `THR * 8 == BN * BK` invariant -- 8 elements per thread per
 *      K-step -- is preserved, so the tile/warp shape math is unchanged.
 *
 *   3. ZP is read as uint8 directly (not pre-converted to fp16) since the
 *      nibble unpack of int4 zeros isn't needed. Zero is applied via the
 *      same `neg_zs = -zp * scale` precomputation, just with a uint8
 *      source.
 *
 * Default zp follows the ONNX MatMulNBits spec: 2^(bits-1) = 128 for
 * bits=8, baked into the USE_ZEROS=false branch as a constexpr.
 * ======================================================================= */

template <int BM_T, int BN_T, int WT_M, int WT_N, bool USE_ZEROS,
          bool BOUNDS_CHECK = false>
__device__ __forceinline__
void GemmFp16I8Impl(
    int M, int N, int K,
    const _Float16* __restrict__ A, int lda,
    const unsigned char* __restrict__ B,
    const _Float16* __restrict__ scales,
    const unsigned char* __restrict__ zeros,
    int group_size, int num_groups_k,
    _Float16* __restrict__ C, int ldc,
    int swizzle_n = 4)
{
    constexpr int WM_L   = BM_T / (WT_M * 16);
    constexpr int WN_L   = BN_T / (WT_N * 16);
    constexpr int THR_L  = WM_L * WN_L * 32;
    constexpr int BK_T   = BM_T / (WT_M * WT_N);

    constexpr int PAD_K   = 2;
    constexpr int K_STR   = BK_T + PAD_K;
    constexpr int A_VL    = (BM_T * BK_T) / (THR_L * 4);
    constexpr int A_GRP_K = BK_T / 2;
    constexpr int K_STEPS = BK_T / WMMA_TILE;

    static_assert(A_VL >= 1, "A_VL must be >= 1");
    static_assert(THR_L * 8 == BN_T * BK_T,
                  "B loading balance: THR*8 must equal BN*BK");

    __shared__ _Float16 smA[2][BM_T][K_STR];
    __shared__ _Float16 smB[2][BN_T][K_STR];

    const int tid  = threadIdx.x;
    const int wid  = tid / 32;
    const int lid  = tid % 32;
    const int lane = lid % 16;
    const int sub  = lid / 16;
    const int wrow = wid / WN_L;
    const int wcol = wid % WN_L;

    // Block-to-tile mapping with column swizzle for L2 locality.
    // Splits the grid into a "main" region of (n_tiles/sw)*sw cols where full
    // sw-wide groups apply, and a "tail" region of (n_tiles%sw) leftover cols
    // that uses plain row-major. The previous implementation fell back to
    // row-major only when bx >= n_tiles, which produced both collisions AND
    // missing tiles when n_tiles % sw != 0, leaving those tiles with stale
    // output data from prior kernel launches.
    const int n_tiles  = gridDim.x;
    const int m_tiles  = gridDim.y;
    const int block_id = blockIdx.y * n_tiles + blockIdx.x;
    const int sw          = (n_tiles >= swizzle_n) ? swizzle_n : n_tiles;
    const int main_cols   = (n_tiles / sw) * sw;
    const int main_blocks = main_cols * m_tiles;
    int by, bx;
    if (block_id < main_blocks) {
        const int super = block_id / (sw * m_tiles);
        const int rem   = block_id % (sw * m_tiles);
        by = rem / sw;
        bx = super * sw + rem % sw;
    } else {
        const int tail_id   = block_id - main_blocks;
        const int tail_cols = n_tiles - main_cols;
        by = tail_id / tail_cols;
        bx = main_cols + (tail_id % tail_cols);
    }
    const int row0 = by * BM_T;
    const int col0 = bx * BN_T;

    // Each thread is responsible for an 8-element K-strip in one of the BN
    // columns. With THR*8 == BN*BK, threads divide neatly into
    // (BN columns) x (BK/8 K-strips per column).
    constexpr int B_COL_SHIFT = __builtin_ctz(BK_T / 8);
    const int b_col       = tid >> B_COL_SHIFT;
    const int b_sub       = tid & ((1 << B_COL_SHIFT) - 1);
    const int b_k8        = b_sub << 3;
    const int b_n_g_raw   = col0 + b_col;
    const bool b_valid    = BOUNDS_CHECK ? (b_n_g_raw < N) : true;
    const int b_n_g       = (BOUNDS_CHECK && !b_valid) ? 0 : b_n_g_raw;

    // Per-thread base offsets (constant across the K-loop).
    const int b_elem_base = b_n_g * K + b_k8;
    const int b_gid_base  = b_n_g * num_groups_k;
    // -1 forces a scale load on the first K-step; the group index is derived
    // from the thread's actual k offset (t+b_k8), see issueLoads below.
    int      cached_k_grp = -1;
    _Float16 cached_s     = 0;
    _Float16 neg_zs       = 0;

    float8 acc[WT_M][WT_N];
#pragma unroll
    for (int i = 0; i < WT_M; i++)
#pragma unroll
        for (int j = 0; j < WT_N; j++)
#pragma unroll
            for (int e = 0; e < 8; e++)
                acc[i][j][e] = 0.0f;

    // Register prefetch slots, mirroring the int4 path.
    uint32_t pf_a1[A_VL], pf_a2[A_VL];
    int      pf_am[A_VL], pf_ak[A_VL];
    uint2    pf_b8 = {0, 0};

    auto issueLoads = [&](int t) __attribute__((always_inline)) {
#pragma unroll
        for (int ld = 0; ld < A_VL; ld++) {
            int vid    = tid + ld * THR_L;
            pf_ak[ld]  = (vid % A_GRP_K) * 2;
            pf_am[ld]  = (vid / A_GRP_K) * 2;
            if constexpr (!BOUNDS_CHECK) {
                pf_a1[ld] = *reinterpret_cast<const uint32_t*>(
                                  &A[(row0 + pf_am[ld]) * lda + t + pf_ak[ld]]);
                pf_a2[ld] = *reinterpret_cast<const uint32_t*>(
                                  &A[(row0 + pf_am[ld] + 1) * lda + t + pf_ak[ld]]);
            } else {
                int row_a = row0 + pf_am[ld];
                if (row_a + 1 < M) {
                    pf_a1[ld] = *reinterpret_cast<const uint32_t*>(
                                      &A[row_a * lda + t + pf_ak[ld]]);
                    pf_a2[ld] = *reinterpret_cast<const uint32_t*>(
                                      &A[(row_a + 1) * lda + t + pf_ak[ld]]);
                } else if (row_a < M) {
                    pf_a1[ld] = *reinterpret_cast<const uint32_t*>(
                                      &A[row_a * lda + t + pf_ak[ld]]);
                    pf_a2[ld] = 0;
                } else {
                    pf_a1[ld] = 0;
                    pf_a2[ld] = 0;
                }
            }
        }

        if (b_valid) {
            // Load 8 bytes (= 8 int8 weights) per K-step. K-step is `t`,
            // and per-thread offset within the step is `b_k8`. The base
            // already includes b_k8, so the byte address is `b_elem_base + t`.
            pf_b8 = *reinterpret_cast<const uint2*>(&B[b_elem_base + t]);

            // Group/scale stepping: this thread loads 8 contiguous weights at
            // k=[t+b_k8 .. t+b_k8+7], which lie in one quant group
            // (t+b_k8)/group_size (block_size>=16, b_k8 multiple of 8). Derive
            // the group from the thread's actual k offset, NOT from t alone:
            // when BK_T > group_size a single K-step straddles two groups and
            // the upper half must use a later scale. Cache keyed on the group
            // index so BK_T<=group_size still reuses the load across K-steps.
            const int grp = (t + b_k8) / group_size;
            if (__builtin_expect(grp != cached_k_grp, 0)) {
                cached_k_grp = grp;
                cached_s = scales[grp + b_gid_base];
                if constexpr (USE_ZEROS) {
                    _Float16 zp_h = static_cast<_Float16>(
                                        zeros[grp + b_gid_base]);
                    neg_zs = -zp_h * cached_s;
                } else {
                    // ONNX default zp = 2^(bits-1) = 128 for bits=8.
                    neg_zs = (_Float16)(-128) * cached_s;
                }
            }
        }
    };

    auto storeToShared = [&](int buf) __attribute__((always_inline)) {
        if (b_valid) {
            _Float16 s16 = cached_s;
            _Float16 nzs = neg_zs;
            _Float16 bv[8];

            // Decode 8 uint8 weights from the two 32-bit lanes of pf_b8.
            // For each byte: bv[i] = (byte) * scale + (-zp * scale)
            //                       = (byte - zp) * scale
            // The factored form lets the FMA tree fuse mul+add into one op.
            bv[0] = static_cast<_Float16>((pf_b8.x      ) & 0xFFu) * s16 + nzs;
            bv[1] = static_cast<_Float16>((pf_b8.x >>  8) & 0xFFu) * s16 + nzs;
            bv[2] = static_cast<_Float16>((pf_b8.x >> 16) & 0xFFu) * s16 + nzs;
            bv[3] = static_cast<_Float16>((pf_b8.x >> 24)        ) * s16 + nzs;
            bv[4] = static_cast<_Float16>((pf_b8.y      ) & 0xFFu) * s16 + nzs;
            bv[5] = static_cast<_Float16>((pf_b8.y >>  8) & 0xFFu) * s16 + nzs;
            bv[6] = static_cast<_Float16>((pf_b8.y >> 16) & 0xFFu) * s16 + nzs;
            bv[7] = static_cast<_Float16>((pf_b8.y >> 24)        ) * s16 + nzs;

            *reinterpret_cast<uint2*>(&smB[buf][b_col][b_k8])     =
                *reinterpret_cast<uint2*>(&bv[0]);
            *reinterpret_cast<uint2*>(&smB[buf][b_col][b_k8 + 4]) =
                *reinterpret_cast<uint2*>(&bv[4]);
        } else {
            uint2 zero2 = {0, 0};
            *reinterpret_cast<uint2*>(&smB[buf][b_col][b_k8])     = zero2;
            *reinterpret_cast<uint2*>(&smB[buf][b_col][b_k8 + 4]) = zero2;
        }

#pragma unroll
        for (int ld = 0; ld < A_VL; ld++) {
            *reinterpret_cast<uint32_t*>(&smA[buf][pf_am[ld]    ][pf_ak[ld]]) =
                pf_a1[ld];
            *reinterpret_cast<uint32_t*>(&smA[buf][pf_am[ld] + 1][pf_ak[ld]]) =
                pf_a2[ld];
        }
    };

    auto computeWMMA = [&](int buf) __attribute__((always_inline)) {
#pragma unroll
        for (int ks = 0; ks < K_STEPS; ks++) {
            half16 b_frag[WT_N];
            const int k_off = hipdnn_wmma_k_off(sub);
#pragma unroll
            for (int wn = 0; wn < WT_N; wn++) {
                int noff              = (wcol * WT_N + wn) * WMMA_TILE;
                uint32_t* dst         = reinterpret_cast<uint32_t*>(&b_frag[wn]);
                const uint32_t* src   = reinterpret_cast<const uint32_t*>(
                    &smB[buf][noff + lane][ks * WMMA_TILE + k_off]);
#pragma unroll
                for (int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 2; i++)
                    dst[i] = src[i];
            }
#pragma unroll
            for (int wm = 0; wm < WT_M; wm++) {
                int moff              = (wrow * WT_M + wm) * WMMA_TILE;
                half16 a_frag;
                uint32_t* dst         = reinterpret_cast<uint32_t*>(&a_frag);
                const uint32_t* src   = reinterpret_cast<const uint32_t*>(
                    &smA[buf][moff + lane][ks * WMMA_TILE + k_off]);
#pragma unroll
                for (int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 2; i++)
                    dst[i] = src[i];

#pragma unroll
                for (int wn = 0; wn < WT_N; wn++)
                    acc[wm][wn] = HIPDNN_WMMA_F32_16X16X16_F16(
                        a_frag, b_frag[wn], acc[wm][wn]);
            }
        }
    };

    issueLoads(0);
    storeToShared(0);
    __syncthreads();

    int buf = 0;
    for (int t = BK_T; t < K; t += BK_T) {
        int nxt = 1 - buf;
        issueLoads(t);
        computeWMMA(buf);
        storeToShared(nxt);
        __syncthreads();
        buf = nxt;
    }
    computeWMMA(buf);

#pragma unroll
    for (int wm = 0; wm < WT_M; wm++) {
        int mbase = row0 + (wrow * WT_M + wm) * WMMA_TILE;
#pragma unroll
        for (int wn = 0; wn < WT_N; wn++) {
            int nbase = col0 + (wcol * WT_N + wn) * WMMA_TILE;
            // Row pointer once per tile: see the epilogue of GemmFp16U4Impl.
            const int r0 = hipdnn_wmma_acc_row(sub, 0);
            _Float16* crow = C + static_cast<int64_t>(mbase + r0) * ldc + nbase + lane;
#pragma unroll
            for (int e = 0; e < 8; e++) {
                int r = hipdnn_wmma_acc_row(sub, e);
                _Float16* cp = crow + static_cast<int64_t>(r - r0) * ldc;
                if constexpr (BOUNDS_CHECK) {
                    if (mbase + r < M && nbase + lane < N)
                        *cp = (_Float16)acc[wm][wn][e];
                } else {
                    *cp = (_Float16)acc[wm][wn][e];
                }
            }
        }
    }
}

/* int8 WMMA entry kernels: fused dequant only (no separate-DQ variant in v1) */

template <int BM_T = 128, int BN_T = 128, int WT_M = 2, int WT_N = 2,
          int WAVES_EU = 8, bool BC = false>
__global__
__attribute__((amdgpu_flat_work_group_size(
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N),
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N))))
__attribute__((amdgpu_waves_per_eu(WAVES_EU)))
void MatMulNBitsWMMA_I8_NoZP(
    int M, int N, int K,
    const _Float16* __restrict__ A, int lda,
    const unsigned char* __restrict__ B,
    const _Float16* __restrict__ scales,
    const unsigned char* __restrict__ zeros,
    int group_size, int num_groups_k,
    _Float16* __restrict__ C, int ldc,
    int swizzle_n = 4)
{
    GemmFp16I8Impl<BM_T, BN_T, WT_M, WT_N, false, BC>(
        M, N, K, A, lda, B, scales, zeros,
        group_size, num_groups_k, C, ldc, swizzle_n);
}

template <int BM_T = 128, int BN_T = 128, int WT_M = 2, int WT_N = 2,
          int WAVES_EU = 8, bool BC = false>
__global__
__attribute__((amdgpu_flat_work_group_size(
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N),
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N))))
__attribute__((amdgpu_waves_per_eu(WAVES_EU)))
void MatMulNBitsWMMA_I8_ZP(
    int M, int N, int K,
    const _Float16* __restrict__ A, int lda,
    const unsigned char* __restrict__ B,
    const _Float16* __restrict__ scales,
    const unsigned char* __restrict__ zeros,
    int group_size, int num_groups_k,
    _Float16* __restrict__ C, int ldc,
    int swizzle_n = 4)
{
    GemmFp16I8Impl<BM_T, BN_T, WT_M, WT_N, true, BC>(
        M, N, K, A, lda, B, scales, zeros,
        group_size, num_groups_k, C, ldc, swizzle_n);
}

/* -----------------------------------------------------------------------
 * WMMA-i8 Autotune: subset of the int4 fused tile shapes
 *
 * v1 ships a fused-only path -- no separate-dequant int8 variant -- so
 * the table is the fused subset of kWmmaConfigs. The WT_M=4 (256x128) and
 * WT_N=1 (BN=32) special tile shapes are omitted in v1; the basic
 * 64x64..128x256 sweep covers Qwen3.5-MoE int8 shapes (N in {32, 2048,
 * 4096, 8192}, K=2048) without them.
 * ----------------------------------------------------------------------- */

struct WmmaConfigI8 {
    int bm, bn;
    int swizzle_n;
};

static constexpr WmmaConfigI8 kWmmaI8Configs[] = {
    { 64,  64,  2}, { 64,  64,  4}, { 64,  64,  8}, { 64,  64, 16},
    { 64, 128,  2}, { 64, 128,  4}, { 64, 128,  8}, { 64, 128, 16},
    {128,  64,  2}, {128,  64,  4}, {128,  64,  8}, {128,  64, 16},
    {128, 128,  2}, {128, 128,  4}, {128, 128,  8}, {128, 128, 16},
    {128, 128, 32}, {128, 128, 64},
    {128, 256,  4}, {128, 256,  8}, {128, 256, 16}, {128, 256, 32},
};
static constexpr int kNumWmmaI8Configs =
    static_cast<int>(sizeof(kWmmaI8Configs) / sizeof(kWmmaI8Configs[0]));

static void launchWmmaConfigI8(
    int config_id, hipStream_t stream,
    int M, int N, int K,
    const _Float16* A, int lda,
    const unsigned char* B,
    const _Float16* scales, const unsigned char* zeros,
    int gs, int ngk,
    _Float16* C, int ldc, bool has_zp)
{
    auto& c = kWmmaI8Configs[config_id];
    bool need_bc = (M % c.bm != 0) || (N % c.bn != 0);

#define WMMA_I8_LAUNCH(BM_V, BN_V, BC_V) do {                                 \
    constexpr int WM_  = BM_V / (2 * 16);                                     \
    constexpr int WN_  = BN_V / (2 * 16);                                     \
    constexpr int THR_ = WM_ * WN_ * 32;                                      \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V),                  \
               static_cast<unsigned>((M + BM_V - 1) / BM_V));                 \
    dim3 block_(THR_);                                                        \
    if (has_zp) {                                                             \
        hipLaunchKernelGGL(                                                   \
            HIP_KERNEL_NAME(                                                  \
                MatMulNBitsWMMA_I8_ZP<BM_V, BN_V, 2, 2, 8, BC_V>),            \
            grid_, block_, 0, stream,                                         \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n); \
    } else {                                                                  \
        hipLaunchKernelGGL(                                                   \
            HIP_KERNEL_NAME(                                                  \
                MatMulNBitsWMMA_I8_NoZP<BM_V, BN_V, 2, 2, 8, BC_V>),          \
            grid_, block_, 0, stream,                                         \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n); \
    }                                                                         \
} while (0)

#define WMMA_I8_TILE_CASE(BM_V, BN_V) \
    if (need_bc) WMMA_I8_LAUNCH(BM_V, BN_V, true);  \
    else         WMMA_I8_LAUNCH(BM_V, BN_V, false)

         if (c.bm ==  64 && c.bn ==  64) WMMA_I8_TILE_CASE( 64,  64);
    else if (c.bm ==  64 && c.bn == 128) WMMA_I8_TILE_CASE( 64, 128);
    else if (c.bm == 128 && c.bn ==  64) WMMA_I8_TILE_CASE(128,  64);
    else if (c.bm == 128 && c.bn == 256) WMMA_I8_TILE_CASE(128, 256);
    else                                  WMMA_I8_TILE_CASE(128, 128);

#undef WMMA_I8_TILE_CASE
#undef WMMA_I8_LAUNCH
}

static int tuneWmmaConfigI8(
    hipStream_t stream,
    int M, int N, int K,
    const _Float16* A, int lda,
    const unsigned char* B,
    const _Float16* scales, const unsigned char* zeros,
    int gs, int ngk,
    _Float16* C, int ldc, bool has_zp)
{
    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0);
    hipEventCreate(&ev1);

    float best_ms = 1e30f;
    int   best_id = 12; // 128x128 sw=2: a safe default for typical N>=64
    constexpr int WARMUP = 2;
    constexpr int ITERS  = 5;
    constexpr int kFloorIters = 15;  // extra iters for sub-0.1ms configs

    // Skip large BN tiles when N is too small to benefit.
    auto candidate = [&](int cid) { return kWmmaI8Configs[cid].bn <= N * 2; };

    // Settle the clock once, then peak-of-ITERS per config at that clock; see
    // tuneWmmaConfig for why the offline sweep needs this.
    int settle_id = -1;
    for (int cid = 0; cid < kNumWmmaI8Configs && settle_id < 0; cid++)
        if (candidate(cid)) settle_id = cid;
    if (settle_id >= 0)
        settleClock(ev0, ev1, stream, [&]{
            launchWmmaConfigI8(settle_id, stream, M, N, K, A, lda, B,
                               scales, zeros, gs, ngk, C, ldc, has_zp);
        });

    for (int cid = 0; cid < kNumWmmaI8Configs; cid++) {
        auto& cfg = kWmmaI8Configs[cid];
        if (!candidate(cid)) continue;

        const float cfg_ms = timeConfigPeak(ev0, ev1, stream, WARMUP, ITERS,
                                            kFloorIters, 0.1f, nullptr, [&]{
            launchWmmaConfigI8(cid, stream, M, N, K, A, lda, B,
                               scales, zeros, gs, ngk, C, ldc, has_zp);
        });

        // See tuneWmmaConfig: drain sticky launch errors per candidate.
        hipError_t launch_err = hipGetLastError();
        if (launch_err != hipSuccess) {
            MATMUL_NBITS_AUTOTUNE_LOG(
                "[custom_kernels]   wmma-i8 config[%2d] SKIP launch failed: %s\n",
                cid, hipGetErrorString(launch_err));
            continue;
        }

        MATMUL_NBITS_AUTOTUNE_LOG(
            "[custom_kernels]   wmma-i8 config[%2d] bm=%3d bn=%3d sw=%d : %.4f ms\n",
            cid, cfg.bm, cfg.bn, cfg.swizzle_n, cfg_ms);

        if (cfg_ms < best_ms) {
            best_ms = cfg_ms;
            best_id = cid;
        }
    }

    hipEventDestroy(ev0);
    hipEventDestroy(ev1);

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] WMMA-i8 autotune: M=%d N=%d K=%d gs=%d zp=%s -> "
        "best config[%d] bm=%d bn=%d sw=%d (%.4f ms/iter)\n",
        M, N, K, gs, has_zp ? "yes" : "no",
        best_id, kWmmaI8Configs[best_id].bm, kWmmaI8Configs[best_id].bn,
        kWmmaI8Configs[best_id].swizzle_n, best_ms);

    return best_id;
}

static std::unordered_map<std::string, int> wmma_i8_cache;
static std::mutex wmma_i8_tune_mutex;

static std::string wmmaI8CacheKey(int M, int N, int K, int gs, bool has_zp) {
    return std::to_string(M) + "_" + std::to_string(N) + "_" +
           std::to_string(K) + "_" + std::to_string(gs) + "_" +
           (has_zp ? "1" : "0");
}

static int getOrTuneWmmaConfigI8(
    hipStream_t stream,
    int M, int N, int K,
    const _Float16* A, int lda,
    const unsigned char* B,
    const _Float16* scales, const unsigned char* zeros,
    int gs, int ngk,
    _Float16* C, int ldc, bool has_zp)
{
    std::string key = wmmaI8CacheKey(M, N, K, gs, has_zp);

    std::lock_guard<std::mutex> lock(wmma_i8_tune_mutex);

    auto it = wmma_i8_cache.find(key);
    if (it != wmma_i8_cache.end())
        return it->second;

    int best = tuneWmmaConfigI8(stream, M, N, K, A, lda, B,
                                 scales, zeros, gs, ngk, C, ldc, has_zp);
    wmma_i8_cache[key] = best;

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] WMMA-i8 cache: stored key=\"%s\" -> config[%d] "
        "(cache size=%zu)\n",
        key.c_str(), best, wmma_i8_cache.size());

    return best;
}

/* =======================================================================
 * Section 2d: WMMA kernel for uint3 weights (fused dequant)
 *
 * Mirrors GemmFp16I8Impl above, but decodes the continuous 3-bit bitstream
 * (Section 1c/1d) instead of one-byte-per-weight int8. This is the piece
 * that was missing before: bits=3 previously only had a GEMV + naive
 * fallback (no tensor-core path), so any M >= kBlockDim shape paid for a
 * scalar/GEMV kernel with no data reuse across M rows -- ~20x slower than
 * the uint4 WMMA path on the same shape.
 *
 * ---- Alignment / correctness analysis (the part that actually matters
 * here, since unlike uint4's clean nibble-per-byte packing, 3 bits doesn't
 * divide 8 evenly) ----
 *
 * Every thread decodes an 8-element K-strip per K-step, exactly like the
 * int4/int8 paths (`b_k8` is always a multiple of 8, and the K-loop stride
 * `t` is always a multiple of BK_T, which is itself always a multiple of
 * 8 for every tile config used here -- see kWmmaU3Configs below). The key
 * fact that makes this safe AND simple:
 *
 *     8 values x 3 bits = 24 bits = EXACTLY 3 bytes, no remainder.
 *
 * So for any k0 with k0 % 8 == 0, the 8 values [k0, k0+8) occupy bits
 * [3*k0, 3*k0+24) = bytes [3*k0/8, 3*k0/8 + 3) of the row's bitstream --
 * always a whole number of bytes, no partial-byte straddling at the
 * chunk's own boundaries. And because 24 bits fit inside a single 32-bit
 * register, extracting value i via `(chunk >> 3*i) & 0x7` for i in [0,8)
 * never crosses a *register* boundary either (max shift is 3*7=21, value
 * needs bits [21,24) -- well inside 32). This is simpler than the GEMV
 * kernel's 32-element/96-bit chunks, which DO need special-casing at
 * lanes 10 and 21 where a value straddles two 32-bit words; picking an
 * 8-element granularity here (to match the existing b_k8 convention) sidesteps
 * that entirely.
 *
 * The per-thread byte offset is loaded as a 16-bit read + an 8-bit read
 * (not a single 32-bit "fast" load) specifically to avoid ever touching a
 * 4th byte. A quick bound check confirms this is necessary: the last
 * 8-element chunk of the last row (n=N-1, k0=K-8) sits at byte offset
 * (N-1)*row_bytes + (K-8)*3/8, and reading 3 bytes from there touches
 * exactly up to index N*row_bytes - 1 -- the very last valid byte of the
 * whole B buffer. A naive 4-byte load at that offset would read one byte
 * past the end of the allocation (UB / potential fault). The 2-byte +
 * 1-byte split costs one extra instruction per 8-element chunk but is
 * unconditionally safe for every row, not just interior ones.
 *
 *   B      : uint8 [N, ceil(K*3/8)]              (continuous 3-bit stream)
 *   scales : fp16  [N, num_groups_k]
 *   zeros  : uint8 [N, num_groups_k]             (or NULL, default zp=4)
 *
 * Everything else (A load/prefetch, shared-memory double buffering, WMMA
 * compute, grid swizzle, boundary-checked writeback) is byte-for-byte
 * identical to GemmFp16I8Impl -- only the B decode differs.
 * ======================================================================= */

template <int BM_T, int BN_T, int WT_M, int WT_N, bool USE_ZEROS,
          bool BOUNDS_CHECK = false>
__device__ __forceinline__
void GemmFp16U3Impl(
    int M, int N, int K,
    const _Float16* __restrict__ A, int lda,
    const unsigned char* __restrict__ B,
    const _Float16* __restrict__ scales,
    const unsigned char* __restrict__ zeros,
    int group_size, int num_groups_k,
    _Float16* __restrict__ C, int ldc,
    int swizzle_n = 4)
{
    constexpr int WM_L   = BM_T / (WT_M * 16);
    constexpr int WN_L   = BN_T / (WT_N * 16);
    constexpr int THR_L  = WM_L * WN_L * 32;
    constexpr int BK_T   = BM_T / (WT_M * WT_N);

    constexpr int PAD_K   = 2;
    constexpr int K_STR   = BK_T + PAD_K;
    constexpr int A_VL    = (BM_T * BK_T) / (THR_L * 4);
    constexpr int A_GRP_K = BK_T / 2;
    constexpr int K_STEPS = BK_T / WMMA_TILE;

    static_assert(A_VL >= 1, "A_VL must be >= 1");
    static_assert(THR_L * 8 == BN_T * BK_T,
                  "B loading balance: THR*8 must equal BN*BK");
    static_assert(BK_T % 8 == 0,
                  "BK_T must be a multiple of 8 for byte-exact uint3 chunks");

    __shared__ _Float16 smA[2][BM_T][K_STR];
    __shared__ _Float16 smB[2][BN_T][K_STR];

    const int tid  = threadIdx.x;
    const int wid  = tid / 32;
    const int lid  = tid % 32;
    const int lane = lid % 16;
    const int sub  = lid / 16;
    const int wrow = wid / WN_L;
    const int wcol = wid % WN_L;

    const int n_tiles  = gridDim.x;
    const int m_tiles  = gridDim.y;
    const int block_id = blockIdx.y * n_tiles + blockIdx.x;
    const int sw          = (n_tiles >= swizzle_n) ? swizzle_n : n_tiles;
    const int main_cols   = (n_tiles / sw) * sw;
    const int main_blocks = main_cols * m_tiles;
    int by, bx;
    if (block_id < main_blocks) {
        const int super = block_id / (sw * m_tiles);
        const int rem   = block_id % (sw * m_tiles);
        by = rem / sw;
        bx = super * sw + rem % sw;
    } else {
        const int tail_id   = block_id - main_blocks;
        const int tail_cols = n_tiles - main_cols;
        by = tail_id / tail_cols;
        bx = main_cols + (tail_id % tail_cols);
    }
    const int row0 = by * BM_T;
    const int col0 = bx * BN_T;

    // Each thread owns an 8-element K-strip in one of the BN columns, same
    // division as int4/int8 (THR*8 == BN*BK).
    constexpr int B_COL_SHIFT = __builtin_ctz(BK_T / 8);
    const int b_col       = tid >> B_COL_SHIFT;
    const int b_sub       = tid & ((1 << B_COL_SHIFT) - 1);
    const int b_k8        = b_sub << 3;
    const int b_n_g_raw   = col0 + b_col;
    const bool b_valid    = BOUNDS_CHECK ? (b_n_g_raw < N) : true;
    const int b_n_g       = (BOUNDS_CHECK && !b_valid) ? 0 : b_n_g_raw;

    // K % 32 == 0 (enforced at dispatch) implies K % 8 == 0, so this row
    // stride is always exact -- no ceil-division needed here.
    const int row_bytes    = (K * 3) >> 3;
    // Per-thread fixed byte offset (b_k8 is a multiple of 8, so *3 is
    // always a multiple of 8 -- see the alignment note above).
    const int b_byte_base  = b_n_g * row_bytes + ((b_k8 * 3) >> 3);
    const int b_gid_base   = b_n_g * num_groups_k;
    int      cached_k_grp  = -1;
    _Float16 cached_s      = 0;
    _Float16 neg_zs        = 0;

    float8 acc[WT_M][WT_N];
#pragma unroll
    for (int i = 0; i < WT_M; i++)
#pragma unroll
        for (int j = 0; j < WT_N; j++)
#pragma unroll
            for (int e = 0; e < 8; e++)
                acc[i][j][e] = 0.0f;

    uint32_t pf_a1[A_VL], pf_a2[A_VL];
    int      pf_am[A_VL], pf_ak[A_VL];
    uint32_t pf_b3 = 0;  // low 24 bits = 8 packed 3-bit values

    auto issueLoads = [&](int t) __attribute__((always_inline)) {
#pragma unroll
        for (int ld = 0; ld < A_VL; ld++) {
            int vid    = tid + ld * THR_L;
            pf_ak[ld]  = (vid % A_GRP_K) * 2;
            pf_am[ld]  = (vid / A_GRP_K) * 2;
            if constexpr (!BOUNDS_CHECK) {
                pf_a1[ld] = *reinterpret_cast<const uint32_t*>(
                                  &A[(row0 + pf_am[ld]) * lda + t + pf_ak[ld]]);
                pf_a2[ld] = *reinterpret_cast<const uint32_t*>(
                                  &A[(row0 + pf_am[ld] + 1) * lda + t + pf_ak[ld]]);
            } else {
                int row_a = row0 + pf_am[ld];
                if (row_a + 1 < M) {
                    pf_a1[ld] = *reinterpret_cast<const uint32_t*>(
                                      &A[row_a * lda + t + pf_ak[ld]]);
                    pf_a2[ld] = *reinterpret_cast<const uint32_t*>(
                                      &A[(row_a + 1) * lda + t + pf_ak[ld]]);
                } else if (row_a < M) {
                    pf_a1[ld] = *reinterpret_cast<const uint32_t*>(
                                      &A[row_a * lda + t + pf_ak[ld]]);
                    pf_a2[ld] = 0;
                } else {
                    pf_a1[ld] = 0;
                    pf_a2[ld] = 0;
                }
            }
        }

        if (b_valid) {
            // t is always a multiple of BK_T, which is always a multiple of
            // 8 (static_assert above), so (t*3)>>3 is exact -- no rounding.
            const int off  = b_byte_base + ((t * 3) >> 3);
            const uint32_t lo16 = *reinterpret_cast<const uint16_t*>(&B[off]);
            const uint32_t hi8  = B[off + 2];
            pf_b3 = lo16 | (hi8 << 16);

            // Same group-straddling handling as int4/int8: derive the group
            // from this thread's actual k offset (t+b_k8), not from t alone,
            // and cache across K-steps that share a group.
            const int grp = (t + b_k8) / group_size;
            if (__builtin_expect(grp != cached_k_grp, 0)) {
                cached_k_grp = grp;
                cached_s = scales[grp + b_gid_base];
                if constexpr (USE_ZEROS) {
                    _Float16 zp_h = static_cast<_Float16>(
                                        zeros[grp + b_gid_base]);
                    neg_zs = -zp_h * cached_s;
                } else {
                    // Default zp = 2^(bits-1) = 4 for bits=3.
                    neg_zs = (_Float16)(-4) * cached_s;
                }
            }
        }
    };

    auto storeToShared = [&](int buf) __attribute__((always_inline)) {
        if (b_valid) {
            _Float16 s16 = cached_s;
            _Float16 nzs = neg_zs;
            _Float16 bv[8];

            // 8 values x 3 bits = 24 bits, fully contained in pf_b3's low
            // 24 bits -- no cross-register boundary to handle (max shift
            // 3*7=21, value occupies bits [21,24)).
#pragma unroll
            for (int i = 0; i < 8; i++)
                bv[i] = static_cast<_Float16>((pf_b3 >> (3 * i)) & 0x7u) * s16 + nzs;

            *reinterpret_cast<uint2*>(&smB[buf][b_col][b_k8])     =
                *reinterpret_cast<uint2*>(&bv[0]);
            *reinterpret_cast<uint2*>(&smB[buf][b_col][b_k8 + 4]) =
                *reinterpret_cast<uint2*>(&bv[4]);
        } else {
            uint2 zero2 = {0, 0};
            *reinterpret_cast<uint2*>(&smB[buf][b_col][b_k8])     = zero2;
            *reinterpret_cast<uint2*>(&smB[buf][b_col][b_k8 + 4]) = zero2;
        }

#pragma unroll
        for (int ld = 0; ld < A_VL; ld++) {
            *reinterpret_cast<uint32_t*>(&smA[buf][pf_am[ld]    ][pf_ak[ld]]) =
                pf_a1[ld];
            *reinterpret_cast<uint32_t*>(&smA[buf][pf_am[ld] + 1][pf_ak[ld]]) =
                pf_a2[ld];
        }
    };

    auto computeWMMA = [&](int buf) __attribute__((always_inline)) {
#pragma unroll
        for (int ks = 0; ks < K_STEPS; ks++) {
            half16 b_frag[WT_N];
            const int k_off = hipdnn_wmma_k_off(sub);
#pragma unroll
            for (int wn = 0; wn < WT_N; wn++) {
                int noff              = (wcol * WT_N + wn) * WMMA_TILE;
                uint32_t* dst         = reinterpret_cast<uint32_t*>(&b_frag[wn]);
                const uint32_t* src   = reinterpret_cast<const uint32_t*>(
                    &smB[buf][noff + lane][ks * WMMA_TILE + k_off]);
#pragma unroll
                for (int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 2; i++)
                    dst[i] = src[i];
            }
#pragma unroll
            for (int wm = 0; wm < WT_M; wm++) {
                int moff              = (wrow * WT_M + wm) * WMMA_TILE;
                half16 a_frag;
                uint32_t* dst         = reinterpret_cast<uint32_t*>(&a_frag);
                const uint32_t* src   = reinterpret_cast<const uint32_t*>(
                    &smA[buf][moff + lane][ks * WMMA_TILE + k_off]);
#pragma unroll
                for (int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 2; i++)
                    dst[i] = src[i];

#pragma unroll
                for (int wn = 0; wn < WT_N; wn++)
                    acc[wm][wn] = HIPDNN_WMMA_F32_16X16X16_F16(
                        a_frag, b_frag[wn], acc[wm][wn]);
            }
        }
    };

    issueLoads(0);
    storeToShared(0);
    __syncthreads();

    int buf = 0;
    for (int t = BK_T; t < K; t += BK_T) {
        int nxt = 1 - buf;
        issueLoads(t);
        computeWMMA(buf);
        storeToShared(nxt);
        __syncthreads();
        buf = nxt;
    }
    computeWMMA(buf);

#pragma unroll
    for (int wm = 0; wm < WT_M; wm++) {
        int mbase = row0 + (wrow * WT_M + wm) * WMMA_TILE;
#pragma unroll
        for (int wn = 0; wn < WT_N; wn++) {
            int nbase = col0 + (wcol * WT_N + wn) * WMMA_TILE;
            // Row pointer once per tile: see the epilogue of GemmFp16U4Impl.
            const int r0 = hipdnn_wmma_acc_row(sub, 0);
            _Float16* crow = C + static_cast<int64_t>(mbase + r0) * ldc + nbase + lane;
#pragma unroll
            for (int e = 0; e < 8; e++) {
                int r = hipdnn_wmma_acc_row(sub, e);
                _Float16* cp = crow + static_cast<int64_t>(r - r0) * ldc;
                if constexpr (BOUNDS_CHECK) {
                    if (mbase + r < M && nbase + lane < N)
                        *cp = (_Float16)acc[wm][wn][e];
                } else {
                    *cp = (_Float16)acc[wm][wn][e];
                }
            }
        }
    }
}

template <int BM_T = 128, int BN_T = 128, int WT_M = 2, int WT_N = 2,
          int WAVES_EU = 8, bool BC = false>
__global__
__attribute__((amdgpu_flat_work_group_size(
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N),
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N))))
__attribute__((amdgpu_waves_per_eu(WAVES_EU)))
void MatMulNBitsWMMA_U3_NoZP(
    int M, int N, int K,
    const _Float16* __restrict__ A, int lda,
    const unsigned char* __restrict__ B,
    const _Float16* __restrict__ scales,
    const unsigned char* __restrict__ zeros,
    int group_size, int num_groups_k,
    _Float16* __restrict__ C, int ldc,
    int swizzle_n = 4)
{
    GemmFp16U3Impl<BM_T, BN_T, WT_M, WT_N, false, BC>(
        M, N, K, A, lda, B, scales, zeros,
        group_size, num_groups_k, C, ldc, swizzle_n);
}

template <int BM_T = 128, int BN_T = 128, int WT_M = 2, int WT_N = 2,
          int WAVES_EU = 8, bool BC = false>
__global__
__attribute__((amdgpu_flat_work_group_size(
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N),
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N))))
__attribute__((amdgpu_waves_per_eu(WAVES_EU)))
void MatMulNBitsWMMA_U3_ZP(
    int M, int N, int K,
    const _Float16* __restrict__ A, int lda,
    const unsigned char* __restrict__ B,
    const _Float16* __restrict__ scales,
    const unsigned char* __restrict__ zeros,
    int group_size, int num_groups_k,
    _Float16* __restrict__ C, int ldc,
    int swizzle_n = 4)
{
    GemmFp16U3Impl<BM_T, BN_T, WT_M, WT_N, true, BC>(
        M, N, K, A, lda, B, scales, zeros,
        group_size, num_groups_k, C, ldc, swizzle_n);
}

/* -----------------------------------------------------------------------
 * WMMA-u3 Autotune: same fused-only tile subset as WMMA-i8 (kWmmaI8Configs
 * only uses BM in {64,128} with default WT_M=WT_N=2, so BK_T = BM/4 is
 * always in {16,32} -- both divide 32, so the block_size>=32 && %32==0
 * dispatch gate below guarantees group_size compatibility with every
 * config in this table; no per-config skip logic needed).
 * ----------------------------------------------------------------------- */

/* -----------------------------------------------------------------------
 * uint3 -> fp16 dequant (for the separate-dequant "dq+gemm" path)
 *
 * Decodes the continuous per-row 3-bit bitstream into a dense fp16 [N, K]
 * buffer so the plain fp16 WMMA GEMM (MatMulNBitsFp16GEMM, shared with the
 * bits=4 path) can run at peak WMMA throughput with no in-loop decode.
 * Each thread handles one 8-value chunk: 8 values * 3 bits = 24 bits pack
 * into exactly 3 bytes, so the read never crosses into a 4th byte (same
 * alignment proof as the fused kernel). Mirrors dequant_u4_to_fp16.
 * ----------------------------------------------------------------------- */
__global__ void dequant_u3_to_fp16(
    const unsigned char* __restrict__ B,       // [N, (K*3)/8] bitstream
    const _Float16* __restrict__ scales,       // [N, num_groups_k]
    const unsigned char* __restrict__ zeros,   // [N, num_groups_k] or null
    _Float16* __restrict__ B_fp16,             // [N, K]
    int N, int K, int group_size, int num_groups_k)
{
    int n  = static_cast<int>(blockIdx.y);
    int k8 = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (n >= N || k8 >= K) return;

    int grp = k8 / group_size;
    _Float16 scale = scales[n * num_groups_k + grp];
    // Default zp = 2^(bits-1) = 4 for bits=3 (matches the fused u3 path).
    _Float16 zp = zeros ? static_cast<_Float16>(zeros[n * num_groups_k + grp])
                        : (_Float16)4;
    _Float16 nzs = -zp * scale;

    // K % 32 == 0 (dispatch gate) => K % 8 == 0, so row stride is exact and
    // (k8 * 3) is a multiple of 8 -> byte offset needs no rounding.
    const int row_bytes = (K * 3) >> 3;
    const int off  = n * row_bytes + ((k8 * 3) >> 3);
    const uint32_t lo16 = *reinterpret_cast<const uint16_t*>(&B[off]);
    const uint32_t hi8  = B[off + 2];
    const uint32_t p    = lo16 | (hi8 << 16);  // low 24 bits = 8 packed vals

    _Float16 bv[8];
#pragma unroll
    for (int i = 0; i < 8; i++)
        bv[i] = static_cast<_Float16>((p >> (3 * i)) & 0x7u) * scale + nzs;

    _Float16* dst = &B_fp16[n * K + k8];
    *reinterpret_cast<uint2*>(dst)     = *reinterpret_cast<uint2*>(&bv[0]);
    *reinterpret_cast<uint2*>(dst + 4) = *reinterpret_cast<uint2*>(&bv[4]);
}

static void launchDequantU3(
    hipStream_t stream,
    const unsigned char* B, const _Float16* scales,
    const unsigned char* zeros, _Float16* B_fp16,
    int N, int K, int gs, int ngk)
{
    constexpr int DQ_THR = 256;
    int k_groups = (K + DQ_THR * 8 - 1) / (DQ_THR * 8);
    dim3 dq_grid(static_cast<unsigned>(k_groups), static_cast<unsigned>(N));
    dim3 dq_block(DQ_THR);
    hipLaunchKernelGGL(dequant_u3_to_fp16, dq_grid, dq_block, 0, stream,
                       B, scales, zeros, B_fp16, N, K, gs, ngk);
}

struct WmmaConfigU3 {
    int  bm, bn;
    int  swizzle_n;
    bool fused = true;   // true: fused inline-decode; false: dequant + fp16 GEMM
    int  wt_m = 2, wt_n = 2;
};

static constexpr WmmaConfigU3 kWmmaU3Configs[] = {
    // --- fused inline-decode (bandwidth-optimized, best for small/medium M) ---
    { 64,  64,  2}, { 64,  64,  4}, { 64,  64,  8}, { 64,  64, 16},
    { 64, 128,  2}, { 64, 128,  4}, { 64, 128,  8}, { 64, 128, 16},
    {128,  64,  2}, {128,  64,  4}, {128,  64,  8}, {128,  64, 16},
    {128, 128,  2}, {128, 128,  4}, {128, 128,  8}, {128, 128, 16},
    {128, 128, 32}, {128, 128, 64},
    {128, 256,  4}, {128, 256,  8}, {128, 256, 16}, {128, 256, 32},
    // --- fused inline-decode, 256x128 WT4 (higher compute-to-smem ratio;
    //     matches the bits=4 fused winner on large-K compute-bound GEMMs) ---
    {256, 128,  4, true, 4, 2}, {256, 128,  8, true, 4, 2},
    {256, 128, 16, true, 4, 2}, {256, 128, 32, true, 4, 2},
    // --- separate dequant + plain fp16 WMMA GEMM (peak compute for large M;
    //     reuses the bits=4 MatMulNBitsFp16GEMM kernels, incl. 256x128 WT4) ---
    { 64, 128,  8, false}, {128,  64,  8, false},
    {128, 128,  2, false}, {128, 128,  8, false}, {128, 128, 16, false},
    {128, 128, 32, false},
    {128, 256,  4, false}, {128, 256,  8, false}, {128, 256, 16, false},
    {128, 256, 32, false},
    {256, 128,  4, false, 4, 2}, {256, 128,  8, false, 4, 2},
    {256, 128, 16, false, 4, 2}, {256, 128, 32, false, 4, 2},
};
static constexpr int kNumWmmaU3Configs =
    static_cast<int>(sizeof(kWmmaU3Configs) / sizeof(kWmmaU3Configs[0]));

static void launchWmmaConfigU3(
    int config_id, hipStream_t stream,
    int M, int N, int K,
    const _Float16* A, int lda,
    const unsigned char* B,
    const _Float16* scales, const unsigned char* zeros,
    int gs, int ngk,
    _Float16* C, int ldc, bool has_zp,
    _Float16* B_fp16_buf = nullptr)
{
    auto& c = kWmmaU3Configs[config_id];
    bool need_bc = (M % c.bm != 0) || (N % c.bn != 0);

    /* Separate-dequant path: decode the 3-bit stream to a dense fp16 buffer,
     * then run the plain fp16 WMMA GEMM shared with the bits=4 path. The
     * decode leaves the hot GEMM loop free of any bit-unpacking, letting the
     * WMMA units hit peak throughput on compute-bound (large-M) shapes. */
    if (!c.fused) {
        launchDequantU3(stream, B, scales, zeros, B_fp16_buf, N, K, gs, ngk);

#define U3_FP16_GEMM_LAUNCH(BM_V, BN_V, BC_V) do {                            \
    constexpr int WM_  = BM_V / (2 * 16);                                     \
    constexpr int WN_  = BN_V / (2 * 16);                                     \
    constexpr int THR_ = WM_ * WN_ * 32;                                      \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V),                  \
               static_cast<unsigned>((M + BM_V - 1) / BM_V));                 \
    dim3 block_(THR_);                                                        \
    hipLaunchKernelGGL(                                                       \
        HIP_KERNEL_NAME(MatMulNBitsFp16GEMM<BM_V, BN_V, 2, 2, 8, BC_V>),      \
        grid_, block_, 0, stream,                                             \
        M, N, K, A, lda, B_fp16_buf, C, ldc, c.swizzle_n);                    \
} while (0)

#define U3_FP16_TILE_CASE(BM_V, BN_V) \
    if (need_bc) U3_FP16_GEMM_LAUNCH(BM_V, BN_V, true);  \
    else         U3_FP16_GEMM_LAUNCH(BM_V, BN_V, false)

#define U3_FP16_GEMM_LAUNCH_WT4(BM_V, BN_V, BC_V) do {                        \
    constexpr int WM_  = BM_V / (4 * 16);                                     \
    constexpr int WN_  = BN_V / (2 * 16);                                     \
    constexpr int THR_ = WM_ * WN_ * 32;                                      \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V),                  \
               static_cast<unsigned>((M + BM_V - 1) / BM_V));                 \
    dim3 block_(THR_);                                                        \
    hipLaunchKernelGGL(                                                       \
        HIP_KERNEL_NAME(MatMulNBitsFp16GEMM<BM_V, BN_V, 4, 2, 6, BC_V>),      \
        grid_, block_, 0, stream,                                             \
        M, N, K, A, lda, B_fp16_buf, C, ldc, c.swizzle_n);                    \
} while (0)

#define U3_FP16_TILE_CASE_WT4(BM_V, BN_V) \
    if (need_bc) U3_FP16_GEMM_LAUNCH_WT4(BM_V, BN_V, true);  \
    else         U3_FP16_GEMM_LAUNCH_WT4(BM_V, BN_V, false)

             if (c.wt_m == 4 && c.bm == 256 && c.bn == 128)
                                                 U3_FP16_TILE_CASE_WT4(256, 128);
        else if (c.bm ==  64 && c.bn ==  64) U3_FP16_TILE_CASE( 64,  64);
        else if (c.bm ==  64 && c.bn == 128) U3_FP16_TILE_CASE( 64, 128);
        else if (c.bm == 128 && c.bn ==  64) U3_FP16_TILE_CASE(128,  64);
        else if (c.bm == 128 && c.bn == 256) U3_FP16_TILE_CASE(128, 256);
        else                                  U3_FP16_TILE_CASE(128, 128);

#undef U3_FP16_TILE_CASE_WT4
#undef U3_FP16_GEMM_LAUNCH_WT4
#undef U3_FP16_TILE_CASE
#undef U3_FP16_GEMM_LAUNCH
        return;
    }

#define WMMA_U3_LAUNCH(BM_V, BN_V, BC_V) do {                                \
    constexpr int WM_  = BM_V / (2 * 16);                                     \
    constexpr int WN_  = BN_V / (2 * 16);                                     \
    constexpr int THR_ = WM_ * WN_ * 32;                                      \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V),                  \
               static_cast<unsigned>((M + BM_V - 1) / BM_V));                 \
    dim3 block_(THR_);                                                        \
    if (has_zp) {                                                             \
        hipLaunchKernelGGL(                                                   \
            HIP_KERNEL_NAME(                                                  \
                MatMulNBitsWMMA_U3_ZP<BM_V, BN_V, 2, 2, 8, BC_V>),            \
            grid_, block_, 0, stream,                                         \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n); \
    } else {                                                                  \
        hipLaunchKernelGGL(                                                   \
            HIP_KERNEL_NAME(                                                  \
                MatMulNBitsWMMA_U3_NoZP<BM_V, BN_V, 2, 2, 8, BC_V>),          \
            grid_, block_, 0, stream,                                         \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n); \
    }                                                                         \
} while (0)

#define WMMA_U3_TILE_CASE(BM_V, BN_V) \
    if (need_bc) WMMA_U3_LAUNCH(BM_V, BN_V, true);  \
    else         WMMA_U3_LAUNCH(BM_V, BN_V, false)

#define WMMA_U3_LAUNCH_WT4(BM_V, BN_V, BC_V) do {                            \
    constexpr int WM_  = BM_V / (4 * 16);                                     \
    constexpr int WN_  = BN_V / (2 * 16);                                     \
    constexpr int THR_ = WM_ * WN_ * 32;                                      \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V),                  \
               static_cast<unsigned>((M + BM_V - 1) / BM_V));                 \
    dim3 block_(THR_);                                                        \
    if (has_zp) {                                                             \
        hipLaunchKernelGGL(                                                   \
            HIP_KERNEL_NAME(                                                  \
                MatMulNBitsWMMA_U3_ZP<BM_V, BN_V, 4, 2, 6, BC_V>),            \
            grid_, block_, 0, stream,                                         \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n); \
    } else {                                                                  \
        hipLaunchKernelGGL(                                                   \
            HIP_KERNEL_NAME(                                                  \
                MatMulNBitsWMMA_U3_NoZP<BM_V, BN_V, 4, 2, 6, BC_V>),          \
            grid_, block_, 0, stream,                                         \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n); \
    }                                                                         \
} while (0)

#define WMMA_U3_TILE_CASE_WT4(BM_V, BN_V) \
    if (need_bc) WMMA_U3_LAUNCH_WT4(BM_V, BN_V, true);  \
    else         WMMA_U3_LAUNCH_WT4(BM_V, BN_V, false)

         if (c.wt_m == 4 && c.bm == 256 && c.bn == 128)
                                             WMMA_U3_TILE_CASE_WT4(256, 128);
    else if (c.bm ==  64 && c.bn ==  64) WMMA_U3_TILE_CASE( 64,  64);
    else if (c.bm ==  64 && c.bn == 128) WMMA_U3_TILE_CASE( 64, 128);
    else if (c.bm == 128 && c.bn ==  64) WMMA_U3_TILE_CASE(128,  64);
    else if (c.bm == 128 && c.bn == 256) WMMA_U3_TILE_CASE(128, 256);
    else                                  WMMA_U3_TILE_CASE(128, 128);

#undef WMMA_U3_TILE_CASE_WT4
#undef WMMA_U3_LAUNCH_WT4
#undef WMMA_U3_TILE_CASE
#undef WMMA_U3_LAUNCH
}

static int tuneWmmaConfigU3(
    hipStream_t stream,
    int M, int N, int K,
    const _Float16* A, int lda,
    const unsigned char* B,
    const _Float16* scales, const unsigned char* zeros,
    int gs, int ngk,
    _Float16* C, int ldc, bool has_zp,
    const HipMatmulNbitsWorkspace* workspace)
{
    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0);
    hipEventCreate(&ev1);

    float best_ms = 1e30f;
    int   best_id = 12; // 128x128 sw=2: a safe default for typical N>=64
    constexpr int WARMUP = 2;
    constexpr int ITERS  = 7;

    // Scratch fp16 buffer for the separate-dequant configs (fused=false).
    _Float16* dq_buf = ensureDqBuffer(N, K, workspace, /*required=*/false);

    // --- Clock settle -------------------------------------------------------
    // Autotune compares configs by wall-time, so every config must be measured
    // at the SAME GPU clock. Right after a cold start the GPU runs at boost
    // clock and decays toward a lower sustained clock under load; a plain
    // sequential sweep therefore times early configs while boosted and late
    // configs while throttled, biasing the choice by table position (e.g. the
    // dq+gemm configs, which sit last, looked ~30-40% slower than they really
    // are). Drive a fixed compute load until per-iter latency plateaus (and for
    // at least ~60 ms, so we don't accept the still-boosted plateau of the very
    // first few iters) so all measurements happen at the steady-state clock.
    {
        float prev = 1e30f, cur = 0.0f, total = 0.0f;
        int stable = 0;
        for (int i = 0; i < 200 && stable < 3 && total < 200.0f; i++) {
            hipEventRecord(ev0, stream);
            launchWmmaConfigU3(12, stream, M, N, K, A, lda, B,
                               scales, zeros, gs, ngk, C, ldc, has_zp, dq_buf);
            hipEventRecord(ev1, stream);
            hipEventSynchronize(ev1);
            hipEventElapsedTime(&cur, ev0, ev1);
            if (total >= 60.0f && cur <= prev * 1.02f) stable++;
            else                                       stable = 0;
            prev = cur;
            total += cur;
        }
    }

    for (int cid = 0; cid < kNumWmmaU3Configs; cid++) {
        auto& cfg = kWmmaU3Configs[cid];
        if (cfg.bn > N * 2 || (!cfg.fused && !dq_buf)) continue;

        for (int w = 0; w < WARMUP; w++)
            launchWmmaConfigU3(cid, stream, M, N, K, A, lda, B,
                               scales, zeros, gs, ngk, C, ldc, has_zp, dq_buf);

        // Clocks are settled (above), so a single summed timing over ITERS is a
        // stable, order-independent estimate of steady-state latency.
        hipEventRecord(ev0, stream);
        for (int i = 0; i < ITERS; i++)
            launchWmmaConfigU3(cid, stream, M, N, K, A, lda, B,
                               scales, zeros, gs, ngk, C, ldc, has_zp, dq_buf);
        hipEventRecord(ev1, stream);
        hipEventSynchronize(ev1);

        // See tuneWmmaConfig: drain sticky launch errors per candidate.
        hipError_t launch_err = hipGetLastError();
        if (launch_err != hipSuccess) {
            MATMUL_NBITS_AUTOTUNE_LOG(
                "[custom_kernels]   wmma-u3 config[%2d] SKIP launch failed: %s\n",
                cid, hipGetErrorString(launch_err));
            continue;
        }

        float ms = 0.0f;
        hipEventElapsedTime(&ms, ev0, ev1);

        MATMUL_NBITS_AUTOTUNE_LOG(
            "[custom_kernels]   wmma-u3 config[%2d] %s bm=%3d bn=%3d sw=%d : %.4f ms\n",
            cid, cfg.fused ? "fused " : "dq+gem",
            cfg.bm, cfg.bn, cfg.swizzle_n, ms / ITERS);

        if (ms < best_ms) {
            best_ms = ms;
            best_id = cid;
        }
    }

    hipEventDestroy(ev0);
    hipEventDestroy(ev1);

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] WMMA-u3 autotune: M=%d N=%d K=%d gs=%d zp=%s -> "
        "best config[%d] %s bm=%d bn=%d sw=%d (%.4f ms/iter)\n",
        M, N, K, gs, has_zp ? "yes" : "no",
        best_id, kWmmaU3Configs[best_id].fused ? "fused" : "dq+gemm",
        kWmmaU3Configs[best_id].bm, kWmmaU3Configs[best_id].bn,
        kWmmaU3Configs[best_id].swizzle_n, best_ms / ITERS);

    return best_id;
}

static std::unordered_map<std::string, int> wmma_u3_cache;
static std::mutex wmma_u3_tune_mutex;

static std::string wmmaU3CacheKey(int M, int N, int K, int gs, bool has_zp) {
    return std::to_string(M) + "_" + std::to_string(N) + "_" +
           std::to_string(K) + "_" + std::to_string(gs) + "_" +
           (has_zp ? "1" : "0");
}

static int getOrTuneWmmaConfigU3(
    hipStream_t stream,
    int M, int N, int K,
    const _Float16* A, int lda,
    const unsigned char* B,
    const _Float16* scales, const unsigned char* zeros,
    int gs, int ngk,
    _Float16* C, int ldc, bool has_zp,
    const HipMatmulNbitsWorkspace* workspace)
{
    std::string key = wmmaU3CacheKey(M, N, K, gs, has_zp);

    std::lock_guard<std::mutex> lock(wmma_u3_tune_mutex);

    auto it = wmma_u3_cache.find(key);
    if (it != wmma_u3_cache.end())
        return it->second;

    int best = tuneWmmaConfigU3(stream, M, N, K, A, lda, B,
                                 scales, zeros, gs, ngk, C, ldc, has_zp, workspace);
    wmma_u3_cache[key] = best;

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] WMMA-u3 cache: stored key=\"%s\" -> config[%d] "
        "(cache size=%zu)\n",
        key.c_str(), best, wmma_u3_cache.size());

    return best;
}

/* =======================================================================
 * Section 2e: WMMA kernel for uint2 weights (fused dequant)
 *
 * Mirrors GemmFp16U3Impl above, but decodes the 2-bit stream instead of
 * the 3-bit one. Even simpler: 8 values x 2 bits = 16 bits = EXACTLY 2
 * bytes, so each thread's 8-element K-strip is a single naturally-aligned
 * uint16 load (b_k8 and t are multiples of 8, so byte offset (k*2)>>3 is
 * always even) and extracting value i via `(chunk >> 2*i) & 0x3` never
 * crosses a register boundary (max shift 2*7=14, value bits [14,16)).
 *
 *   B      : uint8 [N, (K*2)/8]                  (2-bit stream, 4 vals/byte)
 *   scales : fp16  [N, num_groups_k]
 *   zeros  : ZPT   [N, num_groups_k]             (or NULL, default zp=2)
 *
 * ZPT selects the zero-point element type: `unsigned char` for the ONNX
 * packed-integer convention, or `_Float16` for models that supply fractional
 * FP16 zero-points (e.g. AMD Quark 2-bit, zp = 1.5). Only the per-group zp load
 * differs; the fused inline-decode WMMA math is identical, so the FP16 path is
 * as fast as the uint8 one.
 *
 * Everything else is byte-for-byte identical to GemmFp16U3Impl.
 * ======================================================================= */

template <int BM_T, int BN_T, int WT_M, int WT_N, bool USE_ZEROS,
          bool BOUNDS_CHECK = false, typename ZPT = unsigned char>
__device__ __forceinline__
void GemmFp16U2Impl(
    int M, int N, int K,
    const _Float16* __restrict__ A, int lda,
    const unsigned char* __restrict__ B,
    const _Float16* __restrict__ scales,
    const ZPT* __restrict__ zeros,
    int group_size, int num_groups_k,
    _Float16* __restrict__ C, int ldc,
    int swizzle_n = 4)
{
    constexpr int WM_L   = BM_T / (WT_M * 16);
    constexpr int WN_L   = BN_T / (WT_N * 16);
    constexpr int THR_L  = WM_L * WN_L * 32;
    constexpr int BK_T   = BM_T / (WT_M * WT_N);

    constexpr int PAD_K   = 2;
    constexpr int K_STR   = BK_T + PAD_K;
    constexpr int A_VL    = (BM_T * BK_T) / (THR_L * 4);
    constexpr int A_GRP_K = BK_T / 2;
    constexpr int K_STEPS = BK_T / WMMA_TILE;

    static_assert(A_VL >= 1, "A_VL must be >= 1");
    static_assert(THR_L * 8 == BN_T * BK_T,
                  "B loading balance: THR*8 must equal BN*BK");
    static_assert(BK_T % 8 == 0,
                  "BK_T must be a multiple of 8 for byte-exact uint2 chunks");

    __shared__ _Float16 smA[2][BM_T][K_STR];
    __shared__ _Float16 smB[2][BN_T][K_STR];

    const int tid  = threadIdx.x;
    const int wid  = tid / 32;
    const int lid  = tid % 32;
    const int lane = lid % 16;
    const int sub  = lid / 16;
    const int wrow = wid / WN_L;
    const int wcol = wid % WN_L;

    const int n_tiles  = gridDim.x;
    const int m_tiles  = gridDim.y;
    const int block_id = blockIdx.y * n_tiles + blockIdx.x;
    const int sw          = (n_tiles >= swizzle_n) ? swizzle_n : n_tiles;
    const int main_cols   = (n_tiles / sw) * sw;
    const int main_blocks = main_cols * m_tiles;
    int by, bx;
    if (block_id < main_blocks) {
        const int super = block_id / (sw * m_tiles);
        const int rem   = block_id % (sw * m_tiles);
        by = rem / sw;
        bx = super * sw + rem % sw;
    } else {
        const int tail_id   = block_id - main_blocks;
        const int tail_cols = n_tiles - main_cols;
        by = tail_id / tail_cols;
        bx = main_cols + (tail_id % tail_cols);
    }
    const int row0 = by * BM_T;
    const int col0 = bx * BN_T;

    constexpr int B_COL_SHIFT = __builtin_ctz(BK_T / 8);
    const int b_col       = tid >> B_COL_SHIFT;
    const int b_sub       = tid & ((1 << B_COL_SHIFT) - 1);
    const int b_k8        = b_sub << 3;
    const int b_n_g_raw   = col0 + b_col;
    const bool b_valid    = BOUNDS_CHECK ? (b_n_g_raw < N) : true;
    const int b_n_g       = (BOUNDS_CHECK && !b_valid) ? 0 : b_n_g_raw;

    // K % 32 == 0 (enforced at dispatch) implies K % 4 == 0, so this row
    // stride is exact. b_k8 is a multiple of 8, so (b_k8*2)>>3 = b_k8/4 is
    // a multiple of 2 -> the per-thread uint16 load is always aligned.
    const int row_bytes    = (K * 2) >> 3;
    const int b_byte_base  = b_n_g * row_bytes + ((b_k8 * 2) >> 3);
    const int b_gid_base   = b_n_g * num_groups_k;
    int      cached_k_grp  = -1;
    _Float16 cached_s      = 0;
    _Float16 neg_zs        = 0;

    float8 acc[WT_M][WT_N];
#pragma unroll
    for (int i = 0; i < WT_M; i++)
#pragma unroll
        for (int j = 0; j < WT_N; j++)
#pragma unroll
            for (int e = 0; e < 8; e++)
                acc[i][j][e] = 0.0f;

    uint32_t pf_a1[A_VL], pf_a2[A_VL];
    int      pf_am[A_VL], pf_ak[A_VL];
    uint32_t pf_b2 = 0;  // low 16 bits = 8 packed 2-bit values

    auto issueLoads = [&](int t) __attribute__((always_inline)) {
#pragma unroll
        for (int ld = 0; ld < A_VL; ld++) {
            int vid    = tid + ld * THR_L;
            pf_ak[ld]  = (vid % A_GRP_K) * 2;
            pf_am[ld]  = (vid / A_GRP_K) * 2;
            if constexpr (!BOUNDS_CHECK) {
                pf_a1[ld] = *reinterpret_cast<const uint32_t*>(
                                  &A[(row0 + pf_am[ld]) * lda + t + pf_ak[ld]]);
                pf_a2[ld] = *reinterpret_cast<const uint32_t*>(
                                  &A[(row0 + pf_am[ld] + 1) * lda + t + pf_ak[ld]]);
            } else {
                int row_a = row0 + pf_am[ld];
                if (row_a + 1 < M) {
                    pf_a1[ld] = *reinterpret_cast<const uint32_t*>(
                                      &A[row_a * lda + t + pf_ak[ld]]);
                    pf_a2[ld] = *reinterpret_cast<const uint32_t*>(
                                      &A[(row_a + 1) * lda + t + pf_ak[ld]]);
                } else if (row_a < M) {
                    pf_a1[ld] = *reinterpret_cast<const uint32_t*>(
                                      &A[row_a * lda + t + pf_ak[ld]]);
                    pf_a2[ld] = 0;
                } else {
                    pf_a1[ld] = 0;
                    pf_a2[ld] = 0;
                }
            }
        }

        if (b_valid) {
            // t is a multiple of BK_T (multiple of 8), so (t*2)>>3 = t/4 is
            // even -> the 2-byte read is exact and aligned.
            const int off  = b_byte_base + ((t * 2) >> 3);
            pf_b2 = *reinterpret_cast<const uint16_t*>(&B[off]);

            const int grp = (t + b_k8) / group_size;
            if (__builtin_expect(grp != cached_k_grp, 0)) {
                cached_k_grp = grp;
                cached_s = scales[grp + b_gid_base];
                if constexpr (USE_ZEROS) {
                    _Float16 zp_h = static_cast<_Float16>(
                                        zeros[grp + b_gid_base]);
                    neg_zs = -zp_h * cached_s;
                } else {
                    // Default zp = 2^(bits-1) = 2 for bits=2.
                    neg_zs = (_Float16)(-2) * cached_s;
                }
            }
        }
    };

    auto storeToShared = [&](int buf) __attribute__((always_inline)) {
        if (b_valid) {
            _Float16 s16 = cached_s;
            _Float16 nzs = neg_zs;
            _Float16 bv[8];

            // 8 values x 2 bits = 16 bits, fully contained in pf_b2's low
            // 16 bits (max shift 2*7=14, value occupies bits [14,16)).
#pragma unroll
            for (int i = 0; i < 8; i++)
                bv[i] = static_cast<_Float16>((pf_b2 >> (2 * i)) & 0x3u) * s16 + nzs;

            *reinterpret_cast<uint2*>(&smB[buf][b_col][b_k8])     =
                *reinterpret_cast<uint2*>(&bv[0]);
            *reinterpret_cast<uint2*>(&smB[buf][b_col][b_k8 + 4]) =
                *reinterpret_cast<uint2*>(&bv[4]);
        } else {
            uint2 zero2 = {0, 0};
            *reinterpret_cast<uint2*>(&smB[buf][b_col][b_k8])     = zero2;
            *reinterpret_cast<uint2*>(&smB[buf][b_col][b_k8 + 4]) = zero2;
        }

#pragma unroll
        for (int ld = 0; ld < A_VL; ld++) {
            *reinterpret_cast<uint32_t*>(&smA[buf][pf_am[ld]    ][pf_ak[ld]]) =
                pf_a1[ld];
            *reinterpret_cast<uint32_t*>(&smA[buf][pf_am[ld] + 1][pf_ak[ld]]) =
                pf_a2[ld];
        }
    };

    auto computeWMMA = [&](int buf) __attribute__((always_inline)) {
#pragma unroll
        for (int ks = 0; ks < K_STEPS; ks++) {
            half16 b_frag[WT_N];
            const int k_off = hipdnn_wmma_k_off(sub);
#pragma unroll
            for (int wn = 0; wn < WT_N; wn++) {
                int noff              = (wcol * WT_N + wn) * WMMA_TILE;
                uint32_t* dst         = reinterpret_cast<uint32_t*>(&b_frag[wn]);
                const uint32_t* src   = reinterpret_cast<const uint32_t*>(
                    &smB[buf][noff + lane][ks * WMMA_TILE + k_off]);
#pragma unroll
                for (int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 2; i++)
                    dst[i] = src[i];
            }
#pragma unroll
            for (int wm = 0; wm < WT_M; wm++) {
                int moff              = (wrow * WT_M + wm) * WMMA_TILE;
                half16 a_frag;
                uint32_t* dst         = reinterpret_cast<uint32_t*>(&a_frag);
                const uint32_t* src   = reinterpret_cast<const uint32_t*>(
                    &smA[buf][moff + lane][ks * WMMA_TILE + k_off]);
#pragma unroll
                for (int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 2; i++)
                    dst[i] = src[i];

#pragma unroll
                for (int wn = 0; wn < WT_N; wn++)
                    acc[wm][wn] = HIPDNN_WMMA_F32_16X16X16_F16(
                        a_frag, b_frag[wn], acc[wm][wn]);
            }
        }
    };

    issueLoads(0);
    storeToShared(0);
    __syncthreads();

    int buf = 0;
    for (int t = BK_T; t < K; t += BK_T) {
        int nxt = 1 - buf;
        issueLoads(t);
        computeWMMA(buf);
        storeToShared(nxt);
        __syncthreads();
        buf = nxt;
    }
    computeWMMA(buf);

#pragma unroll
    for (int wm = 0; wm < WT_M; wm++) {
        int mbase = row0 + (wrow * WT_M + wm) * WMMA_TILE;
#pragma unroll
        for (int wn = 0; wn < WT_N; wn++) {
            int nbase = col0 + (wcol * WT_N + wn) * WMMA_TILE;
            // Row pointer once per tile: see the epilogue of GemmFp16U4Impl.
            const int r0 = hipdnn_wmma_acc_row(sub, 0);
            _Float16* crow = C + static_cast<int64_t>(mbase + r0) * ldc + nbase + lane;
#pragma unroll
            for (int e = 0; e < 8; e++) {
                int r = hipdnn_wmma_acc_row(sub, e);
                _Float16* cp = crow + static_cast<int64_t>(r - r0) * ldc;
                if constexpr (BOUNDS_CHECK) {
                    if (mbase + r < M && nbase + lane < N)
                        *cp = (_Float16)acc[wm][wn][e];
                } else {
                    *cp = (_Float16)acc[wm][wn][e];
                }
            }
        }
    }
}

template <int BM_T = 128, int BN_T = 128, int WT_M = 2, int WT_N = 2,
          int WAVES_EU = 8, bool BC = false, typename ZPT = unsigned char>
__global__
__attribute__((amdgpu_flat_work_group_size(
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N),
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N))))
__attribute__((amdgpu_waves_per_eu(WAVES_EU)))
void MatMulNBitsWMMA_U2_NoZP(
    int M, int N, int K,
    const _Float16* __restrict__ A, int lda,
    const unsigned char* __restrict__ B,
    const _Float16* __restrict__ scales,
    const ZPT* __restrict__ zeros,
    int group_size, int num_groups_k,
    _Float16* __restrict__ C, int ldc,
    int swizzle_n = 4)
{
    GemmFp16U2Impl<BM_T, BN_T, WT_M, WT_N, false, BC, ZPT>(
        M, N, K, A, lda, B, scales, zeros,
        group_size, num_groups_k, C, ldc, swizzle_n);
}

template <int BM_T = 128, int BN_T = 128, int WT_M = 2, int WT_N = 2,
          int WAVES_EU = 8, bool BC = false, typename ZPT = unsigned char>
__global__
__attribute__((amdgpu_flat_work_group_size(
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N),
    GEMM_WG_SZ(BM_T, BN_T, WT_M, WT_N))))
__attribute__((amdgpu_waves_per_eu(WAVES_EU)))
void MatMulNBitsWMMA_U2_ZP(
    int M, int N, int K,
    const _Float16* __restrict__ A, int lda,
    const unsigned char* __restrict__ B,
    const _Float16* __restrict__ scales,
    const ZPT* __restrict__ zeros,
    int group_size, int num_groups_k,
    _Float16* __restrict__ C, int ldc,
    int swizzle_n = 4)
{
    GemmFp16U2Impl<BM_T, BN_T, WT_M, WT_N, true, BC, ZPT>(
        M, N, K, A, lda, B, scales, zeros,
        group_size, num_groups_k, C, ldc, swizzle_n);
}

/* -----------------------------------------------------------------------
 * uint2 -> fp16 dequant (for the separate-dequant "dq+gemm" path).
 * Each thread handles one 8-value chunk: 8 values * 2 bits = 16 bits = a
 * single uint16, so the read never crosses a 3rd byte. Mirrors
 * dequant_u3_to_fp16.
 * ----------------------------------------------------------------------- */
template <typename ZPT = unsigned char>
__global__ void dequant_u2_to_fp16(
    const unsigned char* __restrict__ B,       // [N, (K*2)/8] stream
    const _Float16* __restrict__ scales,       // [N, num_groups_k]
    const ZPT* __restrict__ zeros,             // [N, num_groups_k] or null
    _Float16* __restrict__ B_fp16,             // [N, K]
    int N, int K, int group_size, int num_groups_k)
{
    int n  = static_cast<int>(blockIdx.y);
    int k8 = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    if (n >= N || k8 >= K) return;

    int grp = k8 / group_size;
    _Float16 scale = scales[n * num_groups_k + grp];
    // Default zp = 2^(bits-1) = 2 for bits=2 (matches the fused u2 path).
    _Float16 zp = zeros ? static_cast<_Float16>(zeros[n * num_groups_k + grp])
                        : (_Float16)2;
    _Float16 nzs = -zp * scale;

    const int row_bytes = (K * 2) >> 3;
    const int off  = n * row_bytes + ((k8 * 2) >> 3);
    const uint32_t p = *reinterpret_cast<const uint16_t*>(&B[off]);

    _Float16 bv[8];
#pragma unroll
    for (int i = 0; i < 8; i++)
        bv[i] = static_cast<_Float16>((p >> (2 * i)) & 0x3u) * scale + nzs;

    _Float16* dst = &B_fp16[n * K + k8];
    *reinterpret_cast<uint2*>(dst)     = *reinterpret_cast<uint2*>(&bv[0]);
    *reinterpret_cast<uint2*>(dst + 4) = *reinterpret_cast<uint2*>(&bv[4]);
}

template <typename ZPT = unsigned char>
static void launchDequantU2(
    hipStream_t stream,
    const unsigned char* B, const _Float16* scales,
    const ZPT* zeros, _Float16* B_fp16,
    int N, int K, int gs, int ngk)
{
    constexpr int DQ_THR = 256;
    int k_groups = (K + DQ_THR * 8 - 1) / (DQ_THR * 8);
    dim3 dq_grid(static_cast<unsigned>(k_groups), static_cast<unsigned>(N));
    dim3 dq_block(DQ_THR);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(dequant_u2_to_fp16<ZPT>),
                       dq_grid, dq_block, 0, stream,
                       B, scales, zeros, B_fp16, N, K, gs, ngk);
}

struct WmmaConfigU2 {
    int  bm, bn;
    int  swizzle_n;
    bool fused = true;   // true: fused inline-decode; false: dequant + fp16 GEMM
    int  wt_m = 2, wt_n = 2;
};

static constexpr WmmaConfigU2 kWmmaU2Configs[] = {
    // --- fused inline-decode (bandwidth-optimized, best for small/medium M) ---
    { 64,  64,  2}, { 64,  64,  4}, { 64,  64,  8}, { 64,  64, 16},
    { 64, 128,  2}, { 64, 128,  4}, { 64, 128,  8}, { 64, 128, 16},
    {128,  64,  2}, {128,  64,  4}, {128,  64,  8}, {128,  64, 16},
    {128, 128,  2}, {128, 128,  4}, {128, 128,  8}, {128, 128, 16},
    {128, 128, 32}, {128, 128, 64},
    {128, 256,  4}, {128, 256,  8}, {128, 256, 16}, {128, 256, 32},
    // --- fused inline-decode, 256x128 WT4 ---
    {256, 128,  4, true, 4, 2}, {256, 128,  8, true, 4, 2},
    {256, 128, 16, true, 4, 2}, {256, 128, 32, true, 4, 2},
    // --- separate dequant + plain fp16 WMMA GEMM (peak compute for large M) ---
    { 64, 128,  8, false}, {128,  64,  8, false},
    {128, 128,  2, false}, {128, 128,  8, false}, {128, 128, 16, false},
    {128, 128, 32, false},
    {128, 256,  4, false}, {128, 256,  8, false}, {128, 256, 16, false},
    {128, 256, 32, false},
    {256, 128,  4, false, 4, 2}, {256, 128,  8, false, 4, 2},
    {256, 128, 16, false, 4, 2}, {256, 128, 32, false, 4, 2},
};
static constexpr int kNumWmmaU2Configs =
    static_cast<int>(sizeof(kWmmaU2Configs) / sizeof(kWmmaU2Configs[0]));

// B2 must validate against its own catalog: a W4 geometry with the same tile
// size may have different pipeline fields or no corresponding B2 launch.
static int wmmaU2ConfigFromGeometry(const matmul_lut::WmmaAnswer& g,
                                   const MatmulNbitsWmmaLutCtx& ctx) {
    if (ctx.b_row_bytes != 0 || ctx.m < kBlockDim || ctx.k % 32 != 0 ||
        ctx.gs < 32 || ctx.gs % 32 != 0 || g.ext || g.variant != 0)
        return -1;
    for (int cid = 0; cid < kNumWmmaU2Configs; ++cid) {
        const auto& c = kWmmaU2Configs[cid];
        if (c.bm != g.bm || c.bn != g.bn || c.swizzle_n != g.swizzle_n ||
            c.wt_m != g.wt_m || c.wt_n != g.wt_n || c.fused != g.fused ||
            (c.wt_m == 4 ? 6 : 8) != g.bk)
            continue;
        // With N<32 the existing tuner has no BN-eligible candidates and
        // returns its retained safe default (12). It still bounds N in the
        // kernel; represent that exact fallback rather than inventing a tile.
        const bool small_n_default = ctx.n > 0 && ctx.n < 32 && cid == 12;
        if ((c.bn > ctx.n * 2 && !small_n_default) ||
            (!c.fused && ctx.n > dequantMaxGridY()))
            return -1;
        return cid;
    }
    return -1;
}

static bool matmulNbitsWmmaU2Validator(void* ctx, const matmul_lut::WmmaAnswer& g) {
    return wmmaU2ConfigFromGeometry(g, *static_cast<MatmulNbitsWmmaLutCtx*>(ctx)) >= 0;
}

static int matmulNbitsLutWmmaConfigU2(int M, int N, int K, int gs, bool has_zp) {
    if (!matmulNbitsLutLookupEnabled()) return -1;
    matmul_lut::Request req;
    req.phase = matmul_lut::Phase::Prefill;
    req.bits = 2;
    req.m = M; req.n = N; req.k = K;
    req.group_size = gs; req.has_zp = has_zp;
    MatmulNbitsWmmaLutCtx ctx{M, N, K, gs, 0};
    const auto r = matmul_lut::resolve(req, matmulNbitsWmmaU2Validator, nullptr, &ctx);
    if (r.source == matmul_lut::Source::None) return -1;
    const int cid = wmmaU2ConfigFromGeometry(r.wmma, ctx);
    if (cid >= 0)
        MATMUL_NBITS_AUTOTUNE_LOG(
            "[custom_kernels] LUT hit (src=%d d=%.3f) B2 M=%d N=%d K=%d gs=%d -> config[%d]\n",
            static_cast<int>(r.source), r.distance, M, N, K, gs, cid);
    return cid;
}

template <typename ZPT = unsigned char>
static void launchWmmaConfigU2(
    int config_id, hipStream_t stream,
    int M, int N, int K,
    const _Float16* A, int lda,
    const unsigned char* B,
    const _Float16* scales, const ZPT* zeros,
    int gs, int ngk,
    _Float16* C, int ldc, bool has_zp,
    _Float16* B_fp16_buf = nullptr)
{
    auto& c = kWmmaU2Configs[config_id];
    bool need_bc = (M % c.bm != 0) || (N % c.bn != 0);

    if (!c.fused) {
        launchDequantU2(stream, B, scales, zeros, B_fp16_buf, N, K, gs, ngk);

#define U2_FP16_GEMM_LAUNCH(BM_V, BN_V, BC_V) do {                            \
    constexpr int WM_  = BM_V / (2 * 16);                                     \
    constexpr int WN_  = BN_V / (2 * 16);                                     \
    constexpr int THR_ = WM_ * WN_ * 32;                                      \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V),                  \
               static_cast<unsigned>((M + BM_V - 1) / BM_V));                 \
    dim3 block_(THR_);                                                        \
    hipLaunchKernelGGL(                                                       \
        HIP_KERNEL_NAME(MatMulNBitsFp16GEMM<BM_V, BN_V, 2, 2, 8, BC_V>),      \
        grid_, block_, 0, stream,                                             \
        M, N, K, A, lda, B_fp16_buf, C, ldc, c.swizzle_n);                    \
} while (0)

#define U2_FP16_TILE_CASE(BM_V, BN_V) \
    if (need_bc) U2_FP16_GEMM_LAUNCH(BM_V, BN_V, true);  \
    else         U2_FP16_GEMM_LAUNCH(BM_V, BN_V, false)

#define U2_FP16_GEMM_LAUNCH_WT4(BM_V, BN_V, BC_V) do {                        \
    constexpr int WM_  = BM_V / (4 * 16);                                     \
    constexpr int WN_  = BN_V / (2 * 16);                                     \
    constexpr int THR_ = WM_ * WN_ * 32;                                      \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V),                  \
               static_cast<unsigned>((M + BM_V - 1) / BM_V));                 \
    dim3 block_(THR_);                                                        \
    hipLaunchKernelGGL(                                                       \
        HIP_KERNEL_NAME(MatMulNBitsFp16GEMM<BM_V, BN_V, 4, 2, 6, BC_V>),      \
        grid_, block_, 0, stream,                                             \
        M, N, K, A, lda, B_fp16_buf, C, ldc, c.swizzle_n);                    \
} while (0)

#define U2_FP16_TILE_CASE_WT4(BM_V, BN_V) \
    if (need_bc) U2_FP16_GEMM_LAUNCH_WT4(BM_V, BN_V, true);  \
    else         U2_FP16_GEMM_LAUNCH_WT4(BM_V, BN_V, false)

             if (c.wt_m == 4 && c.bm == 256 && c.bn == 128)
                                                 U2_FP16_TILE_CASE_WT4(256, 128);
        else if (c.bm ==  64 && c.bn ==  64) U2_FP16_TILE_CASE( 64,  64);
        else if (c.bm ==  64 && c.bn == 128) U2_FP16_TILE_CASE( 64, 128);
        else if (c.bm == 128 && c.bn ==  64) U2_FP16_TILE_CASE(128,  64);
        else if (c.bm == 128 && c.bn == 256) U2_FP16_TILE_CASE(128, 256);
        else                                  U2_FP16_TILE_CASE(128, 128);

#undef U2_FP16_TILE_CASE_WT4
#undef U2_FP16_GEMM_LAUNCH_WT4
#undef U2_FP16_TILE_CASE
#undef U2_FP16_GEMM_LAUNCH
        return;
    }

#define WMMA_U2_LAUNCH(BM_V, BN_V, BC_V) do {                                \
    constexpr int WM_  = BM_V / (2 * 16);                                     \
    constexpr int WN_  = BN_V / (2 * 16);                                     \
    constexpr int THR_ = WM_ * WN_ * 32;                                      \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V),                  \
               static_cast<unsigned>((M + BM_V - 1) / BM_V));                 \
    dim3 block_(THR_);                                                        \
    if (has_zp) {                                                             \
        hipLaunchKernelGGL(                                                   \
            HIP_KERNEL_NAME(                                                  \
                MatMulNBitsWMMA_U2_ZP<BM_V, BN_V, 2, 2, 8, BC_V, ZPT>),       \
            grid_, block_, 0, stream,                                         \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n); \
    } else {                                                                  \
        hipLaunchKernelGGL(                                                   \
            HIP_KERNEL_NAME(                                                  \
                MatMulNBitsWMMA_U2_NoZP<BM_V, BN_V, 2, 2, 8, BC_V, ZPT>),     \
            grid_, block_, 0, stream,                                         \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n); \
    }                                                                         \
} while (0)

#define WMMA_U2_TILE_CASE(BM_V, BN_V) \
    if (need_bc) WMMA_U2_LAUNCH(BM_V, BN_V, true);  \
    else         WMMA_U2_LAUNCH(BM_V, BN_V, false)

#define WMMA_U2_LAUNCH_WT4(BM_V, BN_V, BC_V) do {                            \
    constexpr int WM_  = BM_V / (4 * 16);                                     \
    constexpr int WN_  = BN_V / (2 * 16);                                     \
    constexpr int THR_ = WM_ * WN_ * 32;                                      \
    dim3 grid_(static_cast<unsigned>((N + BN_V - 1) / BN_V),                  \
               static_cast<unsigned>((M + BM_V - 1) / BM_V));                 \
    dim3 block_(THR_);                                                        \
    if (has_zp) {                                                             \
        hipLaunchKernelGGL(                                                   \
            HIP_KERNEL_NAME(                                                  \
                MatMulNBitsWMMA_U2_ZP<BM_V, BN_V, 4, 2, 6, BC_V, ZPT>),       \
            grid_, block_, 0, stream,                                         \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n); \
    } else {                                                                  \
        hipLaunchKernelGGL(                                                   \
            HIP_KERNEL_NAME(                                                  \
                MatMulNBitsWMMA_U2_NoZP<BM_V, BN_V, 4, 2, 6, BC_V, ZPT>),     \
            grid_, block_, 0, stream,                                         \
            M, N, K, A, lda, B, scales, zeros, gs, ngk, C, ldc, c.swizzle_n); \
    }                                                                         \
} while (0)

#define WMMA_U2_TILE_CASE_WT4(BM_V, BN_V) \
    if (need_bc) WMMA_U2_LAUNCH_WT4(BM_V, BN_V, true);  \
    else         WMMA_U2_LAUNCH_WT4(BM_V, BN_V, false)

         if (c.wt_m == 4 && c.bm == 256 && c.bn == 128)
                                             WMMA_U2_TILE_CASE_WT4(256, 128);
    else if (c.bm ==  64 && c.bn ==  64) WMMA_U2_TILE_CASE( 64,  64);
    else if (c.bm ==  64 && c.bn == 128) WMMA_U2_TILE_CASE( 64, 128);
    else if (c.bm == 128 && c.bn ==  64) WMMA_U2_TILE_CASE(128,  64);
    else if (c.bm == 128 && c.bn == 256) WMMA_U2_TILE_CASE(128, 256);
    else                                  WMMA_U2_TILE_CASE(128, 128);

#undef WMMA_U2_TILE_CASE_WT4
#undef WMMA_U2_LAUNCH_WT4
#undef WMMA_U2_TILE_CASE
#undef WMMA_U2_LAUNCH
}

template <typename ZPT = unsigned char>
static int tuneWmmaConfigU2(
    hipStream_t stream,
    int M, int N, int K,
    const _Float16* A, int lda,
    const unsigned char* B,
    const _Float16* scales, const ZPT* zeros,
    int gs, int ngk,
    _Float16* C, int ldc, bool has_zp,
    const HipMatmulNbitsWorkspace* workspace)
{
    hipEvent_t ev0, ev1;
    hipEventCreate(&ev0);
    hipEventCreate(&ev1);

    float best_ms = 1e30f;
    int   best_id = 12; // 128x128 sw=2: a safe default for typical N>=64
    constexpr int WARMUP = 2;
    constexpr int ITERS  = 7;

    _Float16* dq_buf = ensureDqBuffer(N, K, workspace, /*required=*/false);

    // --- Clock settle (see tuneWmmaConfigU3 for rationale) ---------------
    {
        float prev = 1e30f, cur = 0.0f, total = 0.0f;
        int stable = 0;
        for (int i = 0; i < 200 && stable < 3 && total < 200.0f; i++) {
            hipEventRecord(ev0, stream);
            launchWmmaConfigU2(12, stream, M, N, K, A, lda, B,
                               scales, zeros, gs, ngk, C, ldc, has_zp, dq_buf);
            hipEventRecord(ev1, stream);
            hipEventSynchronize(ev1);
            hipEventElapsedTime(&cur, ev0, ev1);
            if (total >= 60.0f && cur <= prev * 1.02f) stable++;
            else                                       stable = 0;
            prev = cur;
            total += cur;
        }
    }

    for (int cid = 0; cid < kNumWmmaU2Configs; cid++) {
        auto& cfg = kWmmaU2Configs[cid];
        if (cfg.bn > N * 2 || (!cfg.fused && !dq_buf)) continue;

        for (int w = 0; w < WARMUP; w++)
            launchWmmaConfigU2(cid, stream, M, N, K, A, lda, B,
                               scales, zeros, gs, ngk, C, ldc, has_zp, dq_buf);

        hipEventRecord(ev0, stream);
        for (int i = 0; i < ITERS; i++)
            launchWmmaConfigU2(cid, stream, M, N, K, A, lda, B,
                               scales, zeros, gs, ngk, C, ldc, has_zp, dq_buf);
        hipEventRecord(ev1, stream);
        hipEventSynchronize(ev1);

        // See tuneWmmaConfig: drain sticky launch errors per candidate.
        hipError_t launch_err = hipGetLastError();
        if (launch_err != hipSuccess) {
            MATMUL_NBITS_AUTOTUNE_LOG(
                "[custom_kernels]   wmma-u2 config[%2d] SKIP launch failed: %s\n",
                cid, hipGetErrorString(launch_err));
            continue;
        }

        float ms = 0.0f;
        hipEventElapsedTime(&ms, ev0, ev1);

        MATMUL_NBITS_AUTOTUNE_LOG(
            "[custom_kernels]   wmma-u2 config[%2d] %s bm=%3d bn=%3d sw=%d : %.4f ms\n",
            cid, cfg.fused ? "fused " : "dq+gem",
            cfg.bm, cfg.bn, cfg.swizzle_n, ms / ITERS);

        if (ms < best_ms) {
            best_ms = ms;
            best_id = cid;
        }
    }

    hipEventDestroy(ev0);
    hipEventDestroy(ev1);

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] WMMA-u2 autotune: M=%d N=%d K=%d gs=%d zp=%s -> "
        "best config[%d] %s bm=%d bn=%d sw=%d (%.4f ms/iter)\n",
        M, N, K, gs, has_zp ? "yes" : "no",
        best_id, kWmmaU2Configs[best_id].fused ? "fused" : "dq+gemm",
        kWmmaU2Configs[best_id].bm, kWmmaU2Configs[best_id].bn,
        kWmmaU2Configs[best_id].swizzle_n, best_ms / ITERS);

    return best_id;
}

static std::unordered_map<std::string, int> wmma_u2_cache;
static std::mutex wmma_u2_tune_mutex;

static std::string wmmaU2CacheKey(int M, int N, int K, int gs, bool has_zp,
                                  bool zp_fp16) {
    return std::to_string(M) + "_" + std::to_string(N) + "_" +
           std::to_string(K) + "_" + std::to_string(gs) + "_" +
           (has_zp ? "1" : "0") + "_" + (zp_fp16 ? "f16" : "u8");
}

template <typename ZPT = unsigned char>
static int getOrTuneWmmaConfigU2(
    hipStream_t stream,
    int M, int N, int K,
    const _Float16* A, int lda,
    const unsigned char* B,
    const _Float16* scales, const ZPT* zeros,
    int gs, int ngk,
    _Float16* C, int ldc, bool has_zp,
    const HipMatmulNbitsWorkspace* workspace)
{
    // fp16 (fractional) and uint8 (integer) zero-points compile to distinct
    // kernels, so they must not share a tuned config.
    std::string key = wmmaU2CacheKey(M, N, K, gs, has_zp,
                                     !std::is_same<ZPT, unsigned char>::value);

    std::lock_guard<std::mutex> lock(wmma_u2_tune_mutex);

    auto it = wmma_u2_cache.find(key);
    if (it != wmma_u2_cache.end())
        return it->second;

    int best = matmulNbitsLutWmmaConfigU2(M, N, K, gs, has_zp);
    if (best < 0)
        best = tuneWmmaConfigU2<ZPT>(stream, M, N, K, A, lda, B,
                                   scales, zeros, gs, ngk, C, ldc, has_zp, workspace);
    wmma_u2_cache[key] = best;

    MATMUL_NBITS_AUTOTUNE_LOG(
        "[custom_kernels] WMMA-u2 cache: stored key=\"%s\" -> config[%d] "
        "(cache size=%zu)\n",
        key.c_str(), best, wmma_u2_cache.size());

    return best;
}

/* =======================================================================
 * Section 3: Post-WMMA bias addition (row-major output)
 *
 * C is row-major [M x N] with ldc = N.
 * bias is [N]. Adds bias[n] to every element in column n.
 * Threads sweep N (coalesced along row), blocks sweep M.
 * ======================================================================= */

__global__ void matmul_nbits_add_bias_rowmajor(
    _Float16* __restrict__ C,
    const _Float16* __restrict__ bias,
    int M, int N, int ldc)
{
    int n = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    int m = static_cast<int>(blockIdx.y);
    if (m < M && n < N)
        C[m * ldc + n] += bias[n];
}

/* =======================================================================
 * Section 4: Host-side launcher (extern "C")
 * ======================================================================= */

/* =======================================================================
 * Section 4a: uint8 packed nibble zero_points -> FP16 conversion
 *
 * ONNX MatMulNBits uint8 packed format:  [N, ceil(groups_k/2)]
 *   Each byte holds two 4-bit zero_points:  low nibble = zp[2*i],
 *                                           high nibble = zp[2*i+1]
 * Output FP16 format: [N, groups_k]
 * ======================================================================= */

__global__ void unpack_zp_u8_to_fp16_kernel(
    const unsigned char* __restrict__ zp_packed,
    _Float16* __restrict__ zp_fp16,
    int N, int groups_k, int packed_cols)
{
    int n  = static_cast<int>(blockIdx.y);
    int g2 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= N || g2 >= packed_cols) return;

    unsigned char packed = zp_packed[n * packed_cols + g2];
    int g_lo = g2 * 2;
    int g_hi = g_lo + 1;

    zp_fp16[n * groups_k + g_lo] = static_cast<_Float16>(packed & 0xF);
    if (g_hi < groups_k)
        zp_fp16[n * groups_k + g_hi] = static_cast<_Float16>(packed >> 4);
}

/* Unpack packed nibble ZPs [N, ceil(k_blocks/2)] → [N, k_blocks] uint8,
 * one byte per zero_point (0-15). Needed because the GEMV row-major and
 * naive kernels index zp[n * k_blocks + grp], expecting one value per byte. */
__global__ void unpack_zp_nibbles_to_u8_kernel(
    const uint8_t* __restrict__ packed,
    uint8_t* __restrict__ out,
    int N, int k_blocks, int packed_cols)
{
    int n  = static_cast<int>(blockIdx.y);
    int g2 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= N || g2 >= packed_cols) return;

    uint8_t p = packed[n * packed_cols + g2];
    int g_lo = g2 * 2;
    out[n * k_blocks + g_lo] = p & 0xF;
    if (g_lo + 1 < k_blocks)
        out[n * k_blocks + g_lo + 1] = p >> 4;
}

/* Unpack packed 2-bit ZPs [N, ceil(k_blocks/4)] → [N, k_blocks] uint8, one
 * byte per zero_point (0-3). ONNX MatMulNBits packs zero_points at `bits`
 * bits; for bits=2 that is 4 group-zero_points per byte, LSB-first:
 *   byte = zp[4i] | zp[4i+1]<<2 | zp[4i+2]<<4 | zp[4i+3]<<6
 * The u2 GEMV/WMMA/naive kernels index zp[n * k_blocks + grp], expecting one
 * value per byte, so we spread the packed byte out here (mirrors the nibble
 * unpack used by the bits=4 path). */
__global__ void unpack_zp_2bit_to_u8_kernel(
    const uint8_t* __restrict__ packed,
    uint8_t* __restrict__ out,
    int N, int k_blocks, int packed_cols)
{
    int n  = static_cast<int>(blockIdx.y);
    int g4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= N || g4 >= packed_cols) return;

    uint8_t p = packed[n * packed_cols + g4];
    int g0 = g4 * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int g = g0 + j;
        if (g < k_blocks)
            out[n * k_blocks + g] = (p >> (2 * j)) & 0x3;
    }
}

/* Unpack packed 3-bit ZPs [N, ceil(k_blocks*3/8)] → [N, k_blocks] uint8, one
 * byte per zero_point (0-7). Mirrors the u3 *weight* packing (Section 1c/1d):
 * a continuous per-row 3-bit stream where zero_point g occupies bits
 * [3g, 3g+3), LSB-first, with each row padded to a byte boundary. A 3-bit
 * field spans at most two bytes, so reading the byte pair around the bit
 * offset and shifting recovers the value. One thread per group (unlike the
 * 2-/4-bit kernels' one-thread-per-byte, which can't be used here because
 * fields straddle byte boundaries). */
__global__ void unpack_zp_3bit_to_u8_kernel(
    const uint8_t* __restrict__ packed,
    uint8_t* __restrict__ out,
    int N, int k_blocks, int packed_cols)
{
    int n = static_cast<int>(blockIdx.y);
    int g = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (n >= N || g >= k_blocks) return;

    int bit_pos = g * 3;
    int bp = bit_pos >> 3;
    int sh = bit_pos & 7;
    const uint8_t* row = packed + static_cast<size_t>(n) * packed_cols;
    uint32_t lo = row[bp];
    uint32_t hi = (bp + 1 < packed_cols) ? row[bp + 1] : 0u;
    uint32_t combined = lo | (hi << 8);
    out[n * k_blocks + g] = static_cast<uint8_t>((combined >> sh) & 0x7);
}

// Stand-alone launchers (declared in hip_custom_kernels.h). Used by the
// pointer-keyed cache in lib/Runtime/real/matmul_nbits.cpp so that the
// unpack/convert kernels run at most once per (zero_points pointer) over
// the lifetime of a RuntimeState — instead of once per matmul_nbits call,
// which on 8B asym decode is ~225 redundant launches per Compute().
extern "C" void hip_matmul_nbits_unpack_zp_u8(
    void* stream, const void* zp_packed, void* dst_u8, int N, int groups_k)
{
    int packed_cols = (groups_k + 1) / 2;
    constexpr int THR = 256;
    dim3 grid(static_cast<unsigned>((packed_cols + THR - 1) / THR),
              static_cast<unsigned>(N));
    dim3 block(THR);
    hipLaunchKernelGGL(unpack_zp_nibbles_to_u8_kernel,
                       grid, block, 0, static_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(zp_packed),
                       static_cast<uint8_t*>(dst_u8),
                       N, groups_k, packed_cols);
}

extern "C" void hip_matmul_nbits_unpack_zp_u8_2bit(
    void* stream, const void* zp_packed, void* dst_u8, int N, int groups_k)
{
    int packed_cols = (groups_k + 3) / 4;
    constexpr int THR = 256;
    dim3 grid(static_cast<unsigned>((packed_cols + THR - 1) / THR),
              static_cast<unsigned>(N));
    dim3 block(THR);
    hipLaunchKernelGGL(unpack_zp_2bit_to_u8_kernel,
                       grid, block, 0, static_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(zp_packed),
                       static_cast<uint8_t*>(dst_u8),
                       N, groups_k, packed_cols);
}

extern "C" void hip_matmul_nbits_unpack_zp_u8_3bit(
    void* stream, const void* zp_packed, void* dst_u8, int N, int groups_k)
{
    int packed_cols = (groups_k * 3 + 7) / 8;
    constexpr int THR = 256;
    dim3 grid(static_cast<unsigned>((groups_k + THR - 1) / THR),
              static_cast<unsigned>(N));
    dim3 block(THR);
    hipLaunchKernelGGL(unpack_zp_3bit_to_u8_kernel,
                       grid, block, 0, static_cast<hipStream_t>(stream),
                       static_cast<const uint8_t*>(zp_packed),
                       static_cast<uint8_t*>(dst_u8),
                       N, groups_k, packed_cols);
}

extern "C" void hip_matmul_nbits_convert_zp_fp16(
    void* stream, const void* zp_packed, void* dst_fp16, int N, int groups_k)
{
    int packed_cols = (groups_k + 1) / 2;
    constexpr int THR = 256;
    dim3 grid(static_cast<unsigned>((packed_cols + THR - 1) / THR),
              static_cast<unsigned>(N));
    dim3 block(THR);
    hipLaunchKernelGGL(unpack_zp_u8_to_fp16_kernel,
                       grid, block, 0, static_cast<hipStream_t>(stream),
                       static_cast<const unsigned char*>(zp_packed),
                       static_cast<_Float16*>(dst_fp16),
                       N, groups_k, packed_cols);
}

// Full-weight int4 -> fp16 dequantization into a row-major [N, K] buffer, used
// by the CDNA/wave64 prefill fast path (lib/Runtime/real/matmul_nbits.cpp),
// which lacks WMMA and instead dequantizes B once (weights are constant) and
// calls a hipBLASLt fp16 GEMM. scales/zeros are fp16 [N, num_groups_k]; when
// zeros_fp16 is null the ONNX 4-bit default zero-point (8) is used.
extern "C" void hip_matmul_nbits_dequant_b_fp16(
    void* stream, const void* B_packed, const void* scales_fp16,
    const void* zeros_fp16, void* B_fp16_out, int N, int K, int group_size)
{
    int num_groups_k = (K + group_size - 1) / group_size;
    int threads_along_k = (K + 7) / 8;   // each thread emits 8 contiguous nibbles
    constexpr int THR = 256;
    dim3 grid(static_cast<unsigned>((threads_along_k + THR - 1) / THR),
              static_cast<unsigned>(N));
    dim3 block(THR);
    hipLaunchKernelGGL(dequant_u4_to_fp16, grid, block, 0,
                       static_cast<hipStream_t>(stream),
                       static_cast<const unsigned char*>(B_packed),
                       static_cast<const _Float16*>(scales_fp16),
                       static_cast<const _Float16*>(zeros_fp16),
                       static_cast<_Float16*>(B_fp16_out),
                       N, K, group_size, num_groups_k);
}

/* -----------------------------------------------------------------------
 * fp32 A / fp32 output cast patch (element_size_bytes==4, all bits incl. 8):
 * device-side, vectorized float<->fp16 conversion so the existing fp16
 * compute path (WMMA/GEMV/naive below, and the bits=8 dispatch) runs
 * completely unchanged. Trading a persistent (cached, grow-on-demand) fp16
 * scratch pair for zero per-kernel code duplication -- fp32 is a cold input
 * type, so this keeps the binary small instead of templating every hot
 * int8/int4 kernel on the element type.
 * ----------------------------------------------------------------------- */

__global__ void cast_fp32_to_fp16_kernel(
    const float* __restrict__ src, _Float16* __restrict__ dst,
    int64_t n, int64_t num_vec2)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < num_vec2) {
        float2 v = reinterpret_cast<const float2*>(src)[idx];
        reinterpret_cast<__half2*>(dst)[idx] = __floats2half2_rn(v.x, v.y);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int64_t i = num_vec2 * 2; i < n; ++i)
            dst[i] = static_cast<_Float16>(src[i]);
    }
}

__global__ void cast_fp16_to_fp32_kernel(
    const _Float16* __restrict__ src, float* __restrict__ dst,
    int64_t n, int64_t num_vec2)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < num_vec2) {
        __half2 v = reinterpret_cast<const __half2*>(src)[idx];
        reinterpret_cast<float2*>(dst)[idx] = __half22float2(v);
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        for (int64_t i = num_vec2 * 2; i < n; ++i)
            dst[i] = static_cast<float>(src[i]);
    }
}

static void launchCastFp32ToFp16(hipStream_t stream, const float* src,
                                 _Float16* dst, int64_t n)
{
    int64_t num_vec2 = n / 2;
    constexpr int THR = 256;
    int64_t blocks = (num_vec2 + THR - 1) / THR;
    if (blocks < 1) blocks = 1;
    hipLaunchKernelGGL(cast_fp32_to_fp16_kernel,
                       dim3(static_cast<unsigned>(blocks)), dim3(THR), 0, stream,
                       src, dst, n, num_vec2);
}

static void launchCastFp16ToFp32(hipStream_t stream, const _Float16* src,
                                 float* dst, int64_t n)
{
    int64_t num_vec2 = n / 2;
    constexpr int THR = 256;
    int64_t blocks = (num_vec2 + THR - 1) / THR;
    if (blocks < 1) blocks = 1;
    hipLaunchKernelGGL(cast_fp16_to_fp32_kernel,
                       dim3(static_cast<unsigned>(blocks)), dim3(THR), 0, stream,
                       src, dst, n, num_vec2);
}

// Flat fp32 -> fp16 cast for a MatMulNBits `scales` buffer ([N, num_groups_k],
// n_elems = N * num_groups_k). ONNX MatMulNBits allows scales to carry either
// fp16 or fp32 (independent of the packed-weight dtype); every fast/naive path
// below reads `scales` as a raw `__half`/`_Float16` array, so a fp32 scales
// buffer must be converted once up front (see
// lib/Runtime/real/matmul_nbits.cpp's lookup_or_convert_scale_fp16, which
// caches the converted buffer per weight pointer -- scales are model
// constants, so this is a one-time cost per session).
extern "C" void hip_matmul_nbits_convert_scale_fp32_to_fp16(
    void* stream, const void* scale_fp32, void* scale_fp16_out, int64_t n_elems)
{
    launchCastFp32ToFp16(static_cast<hipStream_t>(stream),
                         static_cast<const float*>(scale_fp32),
                         static_cast<_Float16*>(scale_fp16_out), n_elems);
}

static _Float16* g_fp32cast_a_buf = nullptr;
static size_t    g_fp32cast_a_elems = 0;

static _Float16* g_fp32cast_c_buf = nullptr;
static size_t    g_fp32cast_c_elems = 0;

extern "C" int hip_matmul_nbits_with_workspace(
    void* stream,
    const void* A,
    const void* B,
    const void* scales,
    const void* zero_points,
    const void* bias,
    void* output,
    int64_t M, int64_t N, int64_t K,
    int64_t batch_count,
    int64_t bits,
    int64_t block_size,
    int64_t element_size_bytes,
    int64_t zp_elem_size,
    const void* pre_unpacked_zp_u8,
    const void* pre_unpacked_zp_fp16,
    const HipMatmulNbitsWorkspace* workspace) {
  if (bits != 2 && bits != 3 && bits != 4 && bits != 8) {
    fprintf(stderr,
            "[custom_kernels] hip_matmul_nbits: only bits=2, bits=3, bits=4 "
            "or bits=8 supported, got %lld\n",
            (long long)bits);
    return -1;
  }

  if (M <= 0 || N <= 0 || K <= 0 || batch_count <= 0) return 0;

  // All bits widths (2/3/4/8) route fp32 A/C through the shared fp16 cast
  // scratch: cast A to fp16, run the unchanged fp16 compute path, cast the
  // fp16 result back to fp32. bits=8 is included so the int8 dispatch below
  // stays fp16-only (no element-type template, no code-size growth).
  if (element_size_bytes == 4) {
    hipStream_t cast_stream = static_cast<hipStream_t>(stream);
    const int64_t a_elems = batch_count * M * K;
    const int64_t c_elems = batch_count * M * N;

    hipError_t cast_alloc = hipSuccess;
    _Float16* a_fp16 = ensureScratch(g_fp32cast_a_buf, g_fp32cast_a_elems,
                                    static_cast<size_t>(a_elems), &cast_alloc);
    _Float16* c_fp16 = a_fp16
        ? ensureScratch(g_fp32cast_c_buf, g_fp32cast_c_elems,
                        static_cast<size_t>(c_elems), &cast_alloc)
        : nullptr;
    if (!c_fp16) {
      if (cast_alloc == hipSuccess) cast_alloc = hipErrorInvalidValue;
      fprintf(stderr,
              "[custom_kernels] hip_matmul_nbits: fp32 cast scratch alloc failed: %s\n",
              hipGetErrorString(cast_alloc));
      return static_cast<int>(cast_alloc);
    }

    launchCastFp32ToFp16(cast_stream, static_cast<const float*>(A), a_fp16, a_elems);

    int rc = hip_matmul_nbits_with_workspace(
        stream, a_fp16, B, scales, zero_points, bias, c_fp16,
        M, N, K, batch_count, bits, block_size,
        /*element_size_bytes=*/2, zp_elem_size,
        pre_unpacked_zp_u8, pre_unpacked_zp_fp16, workspace);
    if (rc != 0) return rc;

    launchCastFp16ToFp32(cast_stream, c_fp16, static_cast<float*>(output), c_elems);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr,
              "[custom_kernels] hip_matmul_nbits: fp32 cast convert launch failed: %s\n",
              hipGetErrorString(err));
    }
    return static_cast<int>(err);
  }

  if (element_size_bytes != 2) {
    fprintf(stderr,
            "[custom_kernels] hip_matmul_nbits: only fp16 supported, "
            "got element_size %lld\n",
            (long long)element_size_bytes);
    return -1;
  }

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);

  /* -------------------------------------------------------------------
   * bits=8 path: ONNX MatMulNBits with int8 weights uses an unpacked
   * [N, K] uint8 layout (no nibble packing) and default zp=128. None of
   * the bit-twiddling int4 fast paths apply, so dispatch directly to
   * the dedicated int8 naive kernel. Models that mix bits=4 and bits=8
   * in the same graph (e.g. Qwen3.5-MoE int8 lm_head with int4 expert
   * weights) hit this branch only for the int8 ops; the int4 ops
   * continue through the WMMA / GEMV fast paths below.
   * ------------------------------------------------------------------- */
  if (bits == 8) {
    if (zero_points && zp_elem_size != 1) {
      fprintf(stderr,
              "[custom_kernels] hip_matmul_nbits bits=8: zero_points must "
              "be uint8 (zp_elem_size=1), got zp_elem_size=%lld\n",
              (long long)zp_elem_size);
      return -1;
    }

    // Three int8 paths, in priority order:
    //
    //   1. WMMA-i8 fast path (M >= 16, batch=1, K%32==0, group_size % 32 == 0
    //      and >= 32): autotuned 16x16x16 fp16 WMMA tiles with fused
    //      dequant. Used for prefill-shaped GEMMs (Qwen3.5-MoE int8
    //      lm_head, expert up/gate projections at seq_len > 1).
    //   2. GEMV-i8 path (block_size >= 16): autotuned BLOCK_SIZE x TILE_N
    //      reduction, vectorized B loads. Used for decode (M=1) and small-M
    //      shapes that don't meet WMMA's M>=16 threshold.
    //   3. Naive fallback: thread-per-element kernel for unusual shapes
    //      that fail both gates above.
    //
    // The WMMA path's group_size gate enforces group_size >= BK_T and
    // group_size % BK_T == 0 for all configs in kWmmaI8Configs (max BK_T =
    // 32, min = 16), so groups always align with K-step boundaries inside
    // the kernel. Common quantization (gs in {32, 64, 128}) satisfies it.
    constexpr int kI8GemvMinBs = 16;
    const bool wmma_data_format = (batch_count == 1) && (K % 32 == 0);
    const bool use_wmma_i8 =
        wmma_data_format && (M >= kBlockDim) &&
        (block_size >= 32) && (block_size % 32 == 0) &&
        !hipdnn_device_is_wave64();  // WMMA is RDNA-only; wave64 uses GEMV/naive
    const bool use_gemv_i8 = !use_wmma_i8 && (block_size >= kI8GemvMinBs);

    if (use_wmma_i8) {
      int iM  = static_cast<int>(M);
      int iN  = static_cast<int>(N);
      int iK  = static_cast<int>(K);
      int gs  = static_cast<int>(block_size);
      int ngk = static_cast<int>((K + block_size - 1) / block_size);
      int lda = iK;
      int ldc = iN;

      const auto* a_ptr  = static_cast<const _Float16*>(A);
      const auto* b_ptr  = static_cast<const unsigned char*>(B);
      const auto* s_ptr  = static_cast<const _Float16*>(scales);
      const auto* z_ptr  = static_cast<const unsigned char*>(zero_points);
      auto*       o_ptr  = static_cast<_Float16*>(output);

      bool has_zp = (z_ptr != nullptr);
      int cfg_id = getOrTuneWmmaConfigI8(
          hip_stream, iM, iN, iK, a_ptr, lda, b_ptr,
          s_ptr, z_ptr, gs, ngk, o_ptr, ldc, has_zp);

      CUSTOM_KERNELS_DEBUG_LOG(
          "[custom_kernels] hip_matmul_nbits: int8 WMMA M=%d N=%d K=%d "
          "bs=%d zp=%s bias=%s cfg=%d\n",
          iM, iN, iK, gs, has_zp ? "yes" : "null",
          bias ? "yes" : "null", cfg_id);

      launchWmmaConfigI8(cfg_id, hip_stream, iM, iN, iK, a_ptr, lda, b_ptr,
                         s_ptr, z_ptr, gs, ngk, o_ptr, ldc, has_zp);

      // Bias is added as a separate row-major pass (same kernel as int4 WMMA).
      if (bias) {
        dim3 bias_grid(static_cast<unsigned>((iN + 255) / 256),
                       static_cast<unsigned>(iM));
        dim3 bias_block(256);
        hipLaunchKernelGGL(
            matmul_nbits_add_bias_rowmajor, bias_grid, bias_block,
            0, hip_stream,
            o_ptr, static_cast<const _Float16*>(bias), iM, iN, ldc);
      }
    } else if (use_gemv_i8) {
      const auto* a_ptr  = static_cast<const __half*>(A);
      const auto* b_ptr  = static_cast<const uint8_t*>(B);
      const auto* sc_ptr = static_cast<const __half*>(scales);
      const auto* zp_ptr = static_cast<const uint8_t*>(zero_points);
      const auto* bi_ptr = static_cast<const __half*>(bias);
      auto*       o_ptr  = static_cast<__half*>(output);

      // 1 < M < kBlockDim is the speculative verify band: too many rows to
      // stream the weight once per row, too few for the WMMA-i8 tiles above.
      // The M-blocked kernel reads it once per tile of rows instead. M == 1 is
      // excluded because the two are then the same kernel, and the per-row
      // table has been tuned for that shape for longer.
      if (M > 1 && M < kBlockDim && gemvMBlockedEnabledI8()) {
        int cfg_id = getOrTuneGemvMConfigI8(
            hip_stream, a_ptr, b_ptr, sc_ptr, zp_ptr, bi_ptr, o_ptr,
            M, N, K, batch_count, block_size);

        CUSTOM_KERNELS_DEBUG_LOG(
            "[custom_kernels] hip_matmul_nbits: int8 GEMV M-blocked M=%lld "
            "N=%lld K=%lld batch=%lld bs=%lld zp=%s bias=%s cfg=%d "
            "(tile_n=%d tile_m=%d threads=%d)\n",
            (long long)M, (long long)N, (long long)K, (long long)batch_count,
            (long long)block_size, zero_points ? "yes" : "null",
            bias ? "yes" : "null", cfg_id, kGemvMI8Configs[cfg_id].tile_n,
            kGemvMI8Configs[cfg_id].tile_m, kGemvMI8Configs[cfg_id].threads);

        launchGemvMConfigI8(cfg_id, hip_stream, a_ptr, b_ptr, sc_ptr, zp_ptr,
                            bi_ptr, o_ptr, M, N, K, batch_count, block_size);
      } else {
        int cfg_id = getOrTuneGemvConfigI8(
            hip_stream, a_ptr, b_ptr, sc_ptr, zp_ptr, bi_ptr, o_ptr,
            M, N, K, batch_count, block_size);

        CUSTOM_KERNELS_DEBUG_LOG(
            "[custom_kernels] hip_matmul_nbits: int8 GEMV M=%lld N=%lld "
            "K=%lld batch=%lld bs=%lld zp=%s bias=%s cfg=%d\n",
            (long long)M, (long long)N, (long long)K, (long long)batch_count,
            (long long)block_size, zero_points ? "yes" : "null",
            bias ? "yes" : "null", cfg_id);

        launchGemvConfigI8(cfg_id, hip_stream, a_ptr, b_ptr, sc_ptr, zp_ptr,
                           bi_ptr, o_ptr, M, N, K, batch_count, block_size);
      }
    } else {
      CUSTOM_KERNELS_DEBUG_LOG(
          "[custom_kernels] hip_matmul_nbits: int8 naive M=%lld N=%lld K=%lld "
          "batch=%lld bs=%lld zp=%s bias=%s\n",
          (long long)M, (long long)N, (long long)K, (long long)batch_count,
          (long long)block_size, zero_points ? "yes" : "null",
          bias ? "yes" : "null");

      dim3 blk(kBlockDim, kBlockDim);
      dim3 grd(static_cast<unsigned>((N + kBlockDim - 1) / kBlockDim),
               static_cast<unsigned>((M + kBlockDim - 1) / kBlockDim),
               static_cast<unsigned>(batch_count));

      hipLaunchKernelGGL(
          matmul_nbits_kernel_i8, grd, blk, 0, hip_stream,
          static_cast<const __half*>(A), static_cast<const uint8_t*>(B),
          static_cast<const __half*>(scales),
          static_cast<const uint8_t*>(zero_points),
          static_cast<const __half*>(bias), static_cast<__half*>(output),
          M, N, K, block_size);
    }

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr,
              "[custom_kernels] hip_matmul_nbits int8 launch failed: %s\n",
              hipGetErrorString(err));
    }
    return static_cast<int>(err);
  }

  /* -------------------------------------------------------------------
   * bits=2 path: 2-bit packing, 4 values per byte, LSB-first (Section 1e/1f
   * and 2e above). Because 2 divides 8 evenly this is simultaneously the
   * ONNX MatMulNBits blockwise convention (blob_size = block_size/4 bytes)
   * and a plain continuous per-row 2-bit stream, so the two are byte-
   * identical when block_size % 4 == 0. zero_points (if present) are plain
   * uint8, one byte per group; default zp = 2. Same three dispatch paths as
   * bits=3 (WMMA fast path / GEMV / naive), specialized for the 2-bit decode.
   * ------------------------------------------------------------------- */
  if (bits == 2) {
    // zero_points arrive in one of two element types:
    //   zp_elem_size==1: the ONNX packed 2-bit integer stream (4 per byte),
    //     unpacked by the runtime wrapper to one uint8 per group and handed
    //     back via pre_unpacked_zp_u8 (direct callers may instead pass
    //     one-byte-per-group zp with pre_unpacked_zp_u8 null); default zp = 2.
    //   zp_elem_size==2: per-group FP16 zero-points [N, num_groups_k], used
    //     directly. AMD Quark 2-bit uses a *fractional* zero-point (1.5) so the
    //     non-uniform levels [-1,-1/3,1/3,1] fit (q-1.5)*scale; it must be read
    //     as fp16, never rounded to an integer. The u2 kernels are templated on
    //     the zp element type, so the (already float) dequant math handles the
    //     fractional value at no extra cost to the uint8 path.
    if (zero_points && zp_elem_size != 1 && zp_elem_size != 2) {
      fprintf(stderr,
              "[custom_kernels] hip_matmul_nbits bits=2: zero_points must be "
              "uint8 (zp_elem_size=1) or fp16 (zp_elem_size=2), got "
              "zp_elem_size=%lld\n",
              (long long)zp_elem_size);
      return -1;
    }
    const bool zp_fp16 = (zero_points != nullptr) && (zp_elem_size == 2);

    // uint8 path: prefer the wrapper's one-byte-per-group unpack; fp16 path:
    // zero_points is already [N, num_groups_k] fp16 and used directly.
    const void* z_u2 = zp_fp16 ? zero_points
                       : ((zero_points && pre_unpacked_zp_u8)
                              ? pre_unpacked_zp_u8
                              : zero_points);

    constexpr int kU2GemvMinBs = 32;
    const bool u2_data_format = (batch_count == 1) && (K % 32 == 0);
    const bool use_wmma_u2 =
        u2_data_format && (M >= kBlockDim) &&
        (block_size >= 32) && (block_size % 32 == 0) &&
        !hipdnn_device_is_wave64();  // WMMA is RDNA-only; wave64 uses GEMV/naive
    const bool is_pow2_bs = (block_size & (block_size - 1)) == 0;
    const bool use_gemv_u2 =
        !use_wmma_u2 && is_pow2_bs && (block_size >= kU2GemvMinBs) &&
        (K % 32 == 0);

    if (use_wmma_u2) {
      int iM  = static_cast<int>(M);
      int iN  = static_cast<int>(N);
      int iK  = static_cast<int>(K);
      int gs  = static_cast<int>(block_size);
      int ngk = static_cast<int>((K + block_size - 1) / block_size);
      int lda = iK;
      int ldc = iN;

      const auto* a_ptr = static_cast<const _Float16*>(A);
      const auto* b_ptr = static_cast<const unsigned char*>(B);
      const auto* s_ptr = static_cast<const _Float16*>(scales);
      auto*       o_ptr = static_cast<_Float16*>(output);

      const bool has_zp = (z_u2 != nullptr);

      CUSTOM_KERNELS_DEBUG_LOG(
          "[custom_kernels] hip_matmul_nbits: u2 WMMA M=%d N=%d K=%d "
          "bs=%d zp=%s%s bias=%s\n",
          iM, iN, iK, gs, has_zp ? "yes" : "null", zp_fp16 ? "(fp16)" : "",
          bias ? "yes" : "null");

      if (zp_fp16) {
        const auto* z_ptr = static_cast<const _Float16*>(z_u2);
        int cfg_id = getOrTuneWmmaConfigU2<_Float16>(
            hip_stream, iM, iN, iK, a_ptr, lda, b_ptr,
            s_ptr, z_ptr, gs, ngk, o_ptr, ldc, has_zp, workspace);
        _Float16* dq_buf = kWmmaU2Configs[cfg_id].fused
                               ? nullptr : ensureDqBuffer(iN, iK, workspace, /*required=*/true);
        if (!kWmmaU2Configs[cfg_id].fused && !dq_buf)
          return static_cast<int>(hipErrorOutOfMemory);
        launchWmmaConfigU2<_Float16>(cfg_id, hip_stream, iM, iN, iK, a_ptr, lda,
                                     b_ptr, s_ptr, z_ptr, gs, ngk, o_ptr, ldc,
                                     has_zp, dq_buf);
      } else {
        const auto* z_ptr = static_cast<const unsigned char*>(z_u2);
        int cfg_id = getOrTuneWmmaConfigU2(
            hip_stream, iM, iN, iK, a_ptr, lda, b_ptr,
            s_ptr, z_ptr, gs, ngk, o_ptr, ldc, has_zp, workspace);
        _Float16* dq_buf = kWmmaU2Configs[cfg_id].fused
                               ? nullptr : ensureDqBuffer(iN, iK, workspace, /*required=*/true);
        if (!kWmmaU2Configs[cfg_id].fused && !dq_buf)
          return static_cast<int>(hipErrorOutOfMemory);
        launchWmmaConfigU2(cfg_id, hip_stream, iM, iN, iK, a_ptr, lda, b_ptr,
                           s_ptr, z_ptr, gs, ngk, o_ptr, ldc, has_zp, dq_buf);
      }

      if (bias) {
        dim3 bias_grid(static_cast<unsigned>((iN + 255) / 256),
                       static_cast<unsigned>(iM));
        dim3 bias_block(256);
        hipLaunchKernelGGL(
            matmul_nbits_add_bias_rowmajor, bias_grid, bias_block,
            0, hip_stream,
            o_ptr, static_cast<const _Float16*>(bias), iM, iN, ldc);
      }
    } else if (use_gemv_u2) {
      const auto* a_ptr  = static_cast<const __half*>(A);
      const auto* b_ptr  = static_cast<const uint8_t*>(B);
      const auto* sc_ptr = static_cast<const __half*>(scales);
      const auto* bi_ptr = static_cast<const __half*>(bias);
      auto*       o_ptr  = static_cast<__half*>(output);

      CUSTOM_KERNELS_DEBUG_LOG(
          "[custom_kernels] hip_matmul_nbits: u2 GEMV M=%lld N=%lld "
          "K=%lld batch=%lld bs=%lld zp=%s%s bias=%s\n",
          (long long)M, (long long)N, (long long)K, (long long)batch_count,
          (long long)block_size, zero_points ? "yes" : "null",
          zp_fp16 ? "(fp16)" : "", bias ? "yes" : "null");

      if (zp_fp16) {
        const auto* zp_ptr = static_cast<const __half*>(z_u2);
        int cfg_id = getOrTuneGemvConfigU2<__half>(
            hip_stream, a_ptr, b_ptr, sc_ptr, zp_ptr, bi_ptr, o_ptr,
            M, N, K, batch_count, block_size);
        launchGemvConfigU2<__half>(cfg_id, hip_stream, a_ptr, b_ptr, sc_ptr,
                                   zp_ptr, bi_ptr, o_ptr, M, N, K, batch_count,
                                   block_size);
      } else {
        const auto* zp_ptr = static_cast<const uint8_t*>(z_u2);
        int cfg_id = getOrTuneGemvConfigU2(
            hip_stream, a_ptr, b_ptr, sc_ptr, zp_ptr, bi_ptr, o_ptr,
            M, N, K, batch_count, block_size);
        launchGemvConfigU2(cfg_id, hip_stream, a_ptr, b_ptr, sc_ptr, zp_ptr,
                           bi_ptr, o_ptr, M, N, K, batch_count, block_size);
      }
    } else {
      CUSTOM_KERNELS_DEBUG_LOG(
          "[custom_kernels] hip_matmul_nbits: u2 naive M=%lld N=%lld K=%lld "
          "batch=%lld bs=%lld zp=%s%s bias=%s\n",
          (long long)M, (long long)N, (long long)K, (long long)batch_count,
          (long long)block_size, zero_points ? "yes" : "null",
          zp_fp16 ? "(fp16)" : "", bias ? "yes" : "null");

      dim3 blk(kBlockDim, kBlockDim);
      dim3 grd(static_cast<unsigned>((N + kBlockDim - 1) / kBlockDim),
               static_cast<unsigned>((M + kBlockDim - 1) / kBlockDim),
               static_cast<unsigned>(batch_count));

      if (zp_fp16) {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(matmul_nbits_kernel_u2<__half>), grd, blk, 0,
            hip_stream,
            static_cast<const __half*>(A), static_cast<const uint8_t*>(B),
            static_cast<const __half*>(scales),
            static_cast<const __half*>(z_u2),
            static_cast<const __half*>(bias), static_cast<__half*>(output),
            M, N, K, block_size);
      } else {
        hipLaunchKernelGGL(
            HIP_KERNEL_NAME(matmul_nbits_kernel_u2<uint8_t>), grd, blk, 0,
            hip_stream,
            static_cast<const __half*>(A), static_cast<const uint8_t*>(B),
            static_cast<const __half*>(scales),
            static_cast<const uint8_t*>(z_u2),
            static_cast<const __half*>(bias), static_cast<__half*>(output),
            M, N, K, block_size);
      }
    }

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr,
              "[custom_kernels] hip_matmul_nbits u2 launch failed: %s\n",
              hipGetErrorString(err));
    }
    return static_cast<int>(err);
  }

  /* -------------------------------------------------------------------
   * bits=3 path: continuous-bitstream uint3 weight packing (Section 1c/1d
   * above) — a bandwidth-optimized format for sub-4-bit decode. zero_points
   * follow the ONNX MatMulNBits bits=3 convention: a continuous per-row
   * 3-bit stream ([N, ceil(groups_k*3/8)]), which the runtime wrapper
   * unpacks to one-byte-per-group and hands back via pre_unpacked_zp_u8.
   * Direct callers that already supply one-byte-per-group zp leave it null
   * and the raw zero_points are used as-is.
   *
   * Three paths, in priority order (mirrors the bits=8 dispatch):
   *   1. WMMA-u3 fast path (M >= 16, batch=1, K%32==0, group_size % 32 == 0
   *      and >= 32): autotuned 16x16x16 fp16 WMMA tiles with the 3-bit
   *      bitstream decoded inline (Section 2d) — no separate dequant
   *      buffer, no bandwidth given back. Used for prefill-shaped GEMMs.
   *   2. GEMV-u3 (block_size >= 32, power of two, and K % 32 == 0):
   *      autotuned BLOCK_SIZE x TILE_N reduction with vectorized 96-bit
   *      (uint3) loads, 32 weights per global memory transaction. Used for
   *      decode (M=1) and small-M shapes that don't meet WMMA's threshold.
   *   3. Naive fallback: thread-per-element kernel for shapes that don't
   *      meet either gate above.
   * ------------------------------------------------------------------- */
  if (bits == 3) {
    if (zero_points && zp_elem_size != 1) {
      fprintf(stderr,
              "[custom_kernels] hip_matmul_nbits bits=3: zero_points must "
              "be uint8 (zp_elem_size=1), got zp_elem_size=%lld\n",
              (long long)zp_elem_size);
      return -1;
    }

    // ONNX MatMulNBits packs 3-bit zero_points as a continuous per-row stream
    // ([N, ceil(gk*3/8)]). All u3 kernels below index zp one byte per group,
    // so the runtime wrapper unpacks the stream to one-byte-per-group and
    // hands it back via pre_unpacked_zp_u8. Prefer it when present; direct
    // callers that already supply one-byte-per-group zp leave it null and use
    // zero_points as-is.
    const void* z_u3 = (zero_points && zp_elem_size == 1 && pre_unpacked_zp_u8)
                           ? pre_unpacked_zp_u8
                           : zero_points;

    constexpr int kU3GemvMinBs = 32;
    const bool u3_data_format = (batch_count == 1) && (K % 32 == 0);
    const bool use_wmma_u3 =
        u3_data_format && (M >= kBlockDim) &&
        (block_size >= 32) && (block_size % 32 == 0) &&
        !hipdnn_device_is_wave64();  // WMMA is RDNA-only; wave64 uses GEMV/naive
    const bool is_pow2_bs = (block_size & (block_size - 1)) == 0;
    const bool use_gemv_u3 =
        !use_wmma_u3 && is_pow2_bs && (block_size >= kU3GemvMinBs) &&
        (K % 32 == 0);

    if (use_wmma_u3) {
      int iM  = static_cast<int>(M);
      int iN  = static_cast<int>(N);
      int iK  = static_cast<int>(K);
      int gs  = static_cast<int>(block_size);
      int ngk = static_cast<int>((K + block_size - 1) / block_size);
      int lda = iK;
      int ldc = iN;

      const auto* a_ptr = static_cast<const _Float16*>(A);
      const auto* b_ptr = static_cast<const unsigned char*>(B);
      const auto* s_ptr = static_cast<const _Float16*>(scales);
      const auto* z_ptr = static_cast<const unsigned char*>(z_u3);
      auto*       o_ptr = static_cast<_Float16*>(output);

      bool has_zp = (z_ptr != nullptr);
      int cfg_id = getOrTuneWmmaConfigU3(
          hip_stream, iM, iN, iK, a_ptr, lda, b_ptr,
          s_ptr, z_ptr, gs, ngk, o_ptr, ldc, has_zp, workspace);

      CUSTOM_KERNELS_DEBUG_LOG(
          "[custom_kernels] hip_matmul_nbits: u3 WMMA M=%d N=%d K=%d "
          "bs=%d zp=%s bias=%s cfg=%d\n",
          iM, iN, iK, gs, has_zp ? "yes" : "null",
          bias ? "yes" : "null", cfg_id);

      _Float16* dq_buf = kWmmaU3Configs[cfg_id].fused
                             ? nullptr : ensureDqBuffer(iN, iK, workspace, /*required=*/true);
      if (!kWmmaU3Configs[cfg_id].fused && !dq_buf)
        return static_cast<int>(hipErrorOutOfMemory);
      launchWmmaConfigU3(cfg_id, hip_stream, iM, iN, iK, a_ptr, lda, b_ptr,
                         s_ptr, z_ptr, gs, ngk, o_ptr, ldc, has_zp, dq_buf);

      if (bias) {
        dim3 bias_grid(static_cast<unsigned>((iN + 255) / 256),
                       static_cast<unsigned>(iM));
        dim3 bias_block(256);
        hipLaunchKernelGGL(
            matmul_nbits_add_bias_rowmajor, bias_grid, bias_block,
            0, hip_stream,
            o_ptr, static_cast<const _Float16*>(bias), iM, iN, ldc);
      }
    } else if (use_gemv_u3) {
      const auto* a_ptr  = static_cast<const __half*>(A);
      const auto* b_ptr  = static_cast<const uint8_t*>(B);
      const auto* sc_ptr = static_cast<const __half*>(scales);
      const auto* zp_ptr = static_cast<const uint8_t*>(z_u3);
      const auto* bi_ptr = static_cast<const __half*>(bias);
      auto*       o_ptr  = static_cast<__half*>(output);

      int cfg_id = getOrTuneGemvConfigU3(
          hip_stream, a_ptr, b_ptr, sc_ptr, zp_ptr, bi_ptr, o_ptr,
          M, N, K, batch_count, block_size);

      CUSTOM_KERNELS_DEBUG_LOG(
          "[custom_kernels] hip_matmul_nbits: u3 GEMV M=%lld N=%lld "
          "K=%lld batch=%lld bs=%lld zp=%s bias=%s cfg=%d\n",
          (long long)M, (long long)N, (long long)K, (long long)batch_count,
          (long long)block_size, zero_points ? "yes" : "null",
          bias ? "yes" : "null", cfg_id);

      launchGemvConfigU3(cfg_id, hip_stream, a_ptr, b_ptr, sc_ptr, zp_ptr,
                         bi_ptr, o_ptr, M, N, K, batch_count, block_size);
    } else {
      CUSTOM_KERNELS_DEBUG_LOG(
          "[custom_kernels] hip_matmul_nbits: u3 naive M=%lld N=%lld K=%lld "
          "batch=%lld bs=%lld zp=%s bias=%s\n",
          (long long)M, (long long)N, (long long)K, (long long)batch_count,
          (long long)block_size, zero_points ? "yes" : "null",
          bias ? "yes" : "null");

      dim3 blk(kBlockDim, kBlockDim);
      dim3 grd(static_cast<unsigned>((N + kBlockDim - 1) / kBlockDim),
               static_cast<unsigned>((M + kBlockDim - 1) / kBlockDim),
               static_cast<unsigned>(batch_count));

      hipLaunchKernelGGL(
          matmul_nbits_kernel_u3, grd, blk, 0, hip_stream,
          static_cast<const __half*>(A), static_cast<const uint8_t*>(B),
          static_cast<const __half*>(scales),
          static_cast<const uint8_t*>(z_u3),
          static_cast<const __half*>(bias), static_cast<__half*>(output),
          M, N, K, block_size);
    }

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr,
              "[custom_kernels] hip_matmul_nbits u3 launch failed: %s\n",
              hipGetErrorString(err));
    }
    return static_cast<int>(err);
  }

  // 8..16 rows: the direct-B WMMA kernel (Section 2b-smallm-dense). It reads
  // packed uint4 zero points as they arrive, so it runs before the unpacked
  // copies below are required and the caller need not build them.
  if (batch_count == 1 && (K % 32 == 0) &&
      hip_matmul_nbits_wmma_smallm_claims(M, N, K, bits, block_size,
                                          element_size_bytes)) {
    const bool zp_u4 = zero_points && zp_elem_size == 1;
    const int rc = hip_matmul_nbits_wmma_smallm(
        hip_stream, -1, A, B, scales, zero_points, zp_u4 ? 1 : 0, bias,
        output, M, N, K, block_size);
    if (rc != -1) return rc;
  }

  // Packed nibble ZPs [N, ceil(k_blocks/2)] must be unpacked before use:
  //   - FP16 for WMMA and col-major GEMV paths
  //   - Individual uint8 for row-major GEMV and naive fallback paths
  // When zp_elem_size == 2, zero_points is already FP16 [N, num_groups_k]
  // (not nibble-packed) and is used as zp_for_fp16_paths directly, with no
  // conversion. zp_for_u8_paths is deliberately left unset in that case: the
  // dispatch below never reads it when zp_elem_size==2, because M==1 is
  // routed to the FP16-capable col-major GEMV kernel instead of the
  // uint8-only row-major one (see fp16_zp_ready below) -- reinterpreting the
  // FP16 buffer as raw uint8 bytes there previously produced garbage
  // zero-points.
  // The runtime wrapper (lib/Runtime/real/matmul_nbits.cpp) caches the
  // unpacked buffers per zero_points pointer and passes them via
  // pre_unpacked_zp_{u8,fp16} so we skip the kernel launches here.
  const void* zp_for_fp16_paths = zero_points;
  const void* zp_for_u8_paths = zero_points;
  if (zero_points && zp_elem_size == 1) {
    if (!pre_unpacked_zp_u8) {
      fprintf(stderr,
              "[custom_kernels] hip_matmul_nbits: pre_unpacked_zp_u8 is "
              "required for asym (zp_elem_size==1) path\n");
      return -1;
    }
    zp_for_u8_paths = pre_unpacked_zp_u8;
    // pre_unpacked_zp_fp16 may legitimately be null (the wrapper only fills
    // it for the WMMA / col-major-GEMV-with-M>1 paths). The dispatch below
    // only consumes zp_for_fp16_paths in those branches.
    if (pre_unpacked_zp_fp16)
      zp_for_fp16_paths = pre_unpacked_zp_fp16;
  }
  // True once zp_for_fp16_paths is a genuinely-ready FP16 buffer (or there
  // are no zero points at all): zp_elem_size==2 supplies it directly above;
  // zp_elem_size==1 only pre-builds pre_unpacked_zp_fp16 for M>1 (see the
  // wrapper), so M==1 with zp_elem_size==1 is deliberately excluded here and
  // keeps using the row-major kernel's pre_unpacked_zp_u8 below instead of
  // paying for an extra fp16 conversion on the M==1 decode hot path.
  const bool fp16_zp_ready =
      !zero_points || zp_elem_size == 2 ||
      (zp_elem_size == 1 && pre_unpacked_zp_fp16 != nullptr);

  /* -------------------------------------------------------------------
   * WMMA data format: batch==1 && K%32==0
   *
   * Caller passes row-major A [M, K] and receives row-major C [M, N].
   * WMMA kernel loads A row-major directly (K-first thread mapping for
   * coalesced reads) and writes C row-major (no transposes needed).
   * zero_points (if not NULL) must be FP16 [N, num_groups_k].
   *
   * When M >= kWmmaMinM:   WMMA intrinsics (RDNA3 fast path)
   * When 1 < M < kWmmaMinM: GEMV kernel with COL_MAJOR=true
   * When M == 1:            row-major GEMV, further down
   * ------------------------------------------------------------------- */
  bool wmma_data_format = (batch_count == 1) && (K % 32 == 0);

  // Previously kBlockDim (16). WMMA reads B far more efficiently than the
  // col-major GEMV, but it computes a whole tile of rows whatever M is, so
  // the wasted rows grow as M shrinks and eventually outweigh the read. 8 is
  // the best of the three cutoffs measured on gpt-oss-20b, over interleaved
  // and order-reversed 16k-prefill pairs: -211 ms TTFT (-2.3%) against 16,
  // where moving the whole tier down to 2 is +47 ms, i.e. worse than leaving
  // it alone. 4 and 12 are untested.
  //
  // A single cutoff cannot be right for every shape, because the two sides
  // scale differently and by shape-dependent amounts -- see preferWmmaTier for
  // the measured crossovers (5 to ~28 across four shapes of one model). So the
  // cutoff below is only the fallback for when tuning is off; normally the tier
  // is timed per shape. Override with HIPDNN_EP_MATMUL_WMMA_MIN_M to pin it.
  //
  // Any cutoff is safe for partial tiles: need_bc in launchWmmaConfig selects
  // the bounds-checked variant whenever M is not a multiple of the tile.
  const int kWmmaMinM = wmmaMinM();

  // Both int4 tiers can serve any M >= 2 in the tuned window, so decide by
  // measurement there and by cutoff elsewhere. The two bodies are packaged as
  // callables so the same code runs whether it is being timed or used.
  const bool tier_is_tuned =
      wmma_data_format && !hipdnn_device_is_wave64() &&
      M > 1 && M <= kTierTuneMaxM && wmmaTierTuningEnabled();

  // Defensive guard: the M>1 bits=4 asymmetric prefill paths below (WMMA, the
  // WMMA K-pad variant for K%32!=0, and the col-major GEMV for 1<M<8) all read
  // zero_points as FP16 via zp_for_fp16_paths. If the caller passed packed
  // nibble zero_points (zp_elem_size==1) but no converted FP16 buffer, that
  // pointer is the raw packed-uint8 bytes; reading it as FP16 silently yields
  // garbage zero-points and catastrophically wrong output (this is exactly the
  // K%32!=0 down_proj failure). Fail loudly so the caller converts first via
  // hip_matmul_nbits_convert_zp_fp16. The 1<M<8 && K%32!=0 case is excluded: it
  // uses the row-major uint8 GEMV and legitimately needs no FP16 zp.
  if (bits == 4 && batch_count == 1 && zero_points && zp_elem_size == 1 &&
      pre_unpacked_zp_fp16 == nullptr &&
      (M >= kWmmaMinM || (M > 1 && (K % 32 == 0)))) {
    fprintf(stderr,
            "[custom_kernels] hip_matmul_nbits: bits=4 M>1 asymmetric prefill "
            "(M=%lld N=%lld K=%lld) requires pre_unpacked_zp_fp16; packed-uint8 "
            "zero_points cannot be reinterpreted as FP16. Caller must convert "
            "via hip_matmul_nbits_convert_zp_fp16.\n",
            (long long)M, (long long)N, (long long)K);
    return -1;
  }

  /* int4 prefill with K%32!=0 (e.g. a model whose intermediate_size is not a
   * multiple of 32, so down_proj has K=4304): the WMMA kernel requires K%32==0,
   * so this shape would otherwise fall to the naive kernel on every prefill.
   *
   * Pad K up to the next multiple of 32 and run the *unchanged* WMMA path on a
   * zero-padded copy of A. The extra reduction steps read zero activations, so
   * they contribute nothing and the [M,N] output is unchanged -- no output
   * cropping, since only the contraction dim is padded. The weight rows are
   * already stored padded to full groups (num_groups_k*(group_size/2) bytes),
   * so B needs nothing. K%32==0 shapes never enter here and are byte-for-byte
   * unaffected. Verified against the CPU reference for K=4304. */
  if ((batch_count == 1) && (K % 32 != 0) && M >= kWmmaMinM &&
      !hipdnn_device_is_wave64()) {
    int iM = static_cast<int>(M);
    int iN = static_cast<int>(N);
    int iK = static_cast<int>(K);
    int gs = static_cast<int>(block_size);
    int K_pad = (iK + 31) & ~31;
    // ceil(K/gs); the last group is partial but its storage is padded to full.
    int ngk = static_cast<int>((K + block_size - 1) / block_size);
    int ldc = iN;

    const auto* b_ptr = static_cast<const unsigned char*>(B);
    const auto* s_ptr = static_cast<const _Float16*>(scales);
    const auto* z_ptr = static_cast<const _Float16*>(zp_for_fp16_paths);
    auto* out_ptr = static_cast<_Float16*>(output);
    const bool has_zp = (z_ptr != nullptr);

    CUSTOM_KERNELS_DEBUG_LOG(
        "[custom_kernels] hip_matmul_nbits: WMMA K-pad path M=%d N=%d K=%d -> "
        "K_pad=%d bs=%d zp=%s bias=%s\n",
        iM, iN, iK, K_pad, gs, zero_points ? "yes" : "null",
        bias ? "yes" : "null");

    // Zero-padded copy of A: real [M,K] columns, then the K_pad-K tail zeroed.
    // The tail is re-zeroed every call so the buffer can be reused across
    // shapes with a different K_pad.
    _Float16* a_pad = ensureAPadBuffer(iM, K_pad);
    if (!a_pad) return static_cast<int>(hipErrorOutOfMemory);
    hipMemcpy2DAsync(a_pad, static_cast<size_t>(K_pad) * sizeof(_Float16), A,
                     static_cast<size_t>(iK) * sizeof(_Float16),
                     static_cast<size_t>(iK) * sizeof(_Float16), iM,
                     hipMemcpyDeviceToDevice, hip_stream);
    hipMemset2DAsync(
        reinterpret_cast<char*>(a_pad) + static_cast<size_t>(iK) * sizeof(_Float16),
        static_cast<size_t>(K_pad) * sizeof(_Float16), 0,
        static_cast<size_t>(K_pad - iK) * sizeof(_Float16), iM, hip_stream);

    int wmma_cfg = getOrTuneWmmaConfig(hip_stream, iM, iN, K_pad, a_pad, K_pad,
                                       b_ptr, s_ptr, z_ptr, gs, ngk, out_ptr,
                                       ldc, has_zp, /*b_row_bytes=*/0, workspace);
    _Float16* dq_buf =
        kWmmaConfigs[wmma_cfg].fused ? nullptr : ensureDqBuffer(iN, K_pad, workspace, /*required=*/true);
    if (!kWmmaConfigs[wmma_cfg].fused && !dq_buf)
      return static_cast<int>(hipErrorOutOfMemory);
    launchWmmaConfig(wmma_cfg, hip_stream, iM, iN, K_pad, a_pad, K_pad, b_ptr,
                     s_ptr, z_ptr, gs, ngk, out_ptr, ldc, has_zp, dq_buf);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr,
              "[custom_kernels] hip_matmul_nbits WMMA K-pad launch failed: %s\n",
              hipGetErrorString(err));
      return static_cast<int>(err);
    }

    if (bias) {
      dim3 bias_grid(static_cast<unsigned>((iN + 255) / 256),
                     static_cast<unsigned>(iM));
      hipLaunchKernelGGL(matmul_nbits_add_bias_rowmajor, bias_grid, dim3(256), 0,
                         hip_stream, out_ptr,
                         static_cast<const _Float16*>(bias), iM, iN, ldc);
    }
    return static_cast<int>(hipGetLastError());
  }

  // WMMA is an RDNA3/RDNA4 (wave32) intrinsic. On CDNA (wave64, e.g. MI350)
  // there is no WMMA, so the prefill fast path is unavailable here; int4
  // M>=kWmmaMinM is instead served by the dequant-once + hipBLASLt path in
  // lib/Runtime/real/matmul_nbits.cpp, and any residual case falls through to
  // the correct GEMV/naive fallback below.
  auto run_wmma_int4 = [&]() -> int {
    CUSTOM_KERNELS_DEBUG_LOG(
        "[custom_kernels] hip_matmul_nbits: WMMA fast path M=%lld N=%lld "
        "K=%lld bs=%lld zp=%s bias=%s\n",
        (long long)M, (long long)N, (long long)K, (long long)block_size,
        zero_points ? "yes" : "null", bias ? "yes" : "null");

    int iM  = static_cast<int>(M);
    int iN  = static_cast<int>(N);
    int iK  = static_cast<int>(K);
    int gs  = static_cast<int>(block_size);
    int ngk = static_cast<int>((K + block_size - 1) / block_size);
    int lda = iK;
    int ldc = iN;

    const auto* a_ptr = static_cast<const _Float16*>(A);
    const auto* b_ptr = static_cast<const unsigned char*>(B);
    const auto* s_ptr = static_cast<const _Float16*>(scales);
    const auto* z_ptr = static_cast<const _Float16*>(zp_for_fp16_paths);

    // WMMA writes row-major C directly to caller's output buffer (ldc = N)
    auto* out_ptr = static_cast<_Float16*>(output);

    bool has_zp = (z_ptr != nullptr);
    int wmma_cfg = getOrTuneWmmaConfig(
        hip_stream, iM, iN, iK, a_ptr, lda, b_ptr,
        s_ptr, z_ptr, gs, ngk, out_ptr, ldc, has_zp, /*b_row_bytes=*/0, workspace);

    _Float16* dq_buf = kWmmaConfigs[wmma_cfg].fused
                           ? nullptr : ensureDqBuffer(iN, iK, workspace, /*required=*/true);
    if (!kWmmaConfigs[wmma_cfg].fused && !dq_buf)
      return static_cast<int>(hipErrorOutOfMemory);
    launchWmmaConfig(wmma_cfg, hip_stream,
                     iM, iN, iK, a_ptr, lda, b_ptr,
                     s_ptr, z_ptr, gs, ngk, out_ptr, ldc, has_zp, dq_buf);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr,
              "[custom_kernels] hip_matmul_nbits WMMA launch failed: %s\n",
              hipGetErrorString(err));
      return static_cast<int>(err);
    }

    if (bias) {
      dim3 bias_grid(static_cast<unsigned>((iN + 255) / 256),
                     static_cast<unsigned>(iM));
      dim3 bias_block(256);
      hipLaunchKernelGGL(
          matmul_nbits_add_bias_rowmajor, bias_grid, bias_block,
          0, hip_stream,
          out_ptr, static_cast<const _Float16*>(bias), iM, iN, ldc);

      err = hipGetLastError();
      if (err != hipSuccess) {
        fprintf(stderr,
                "[custom_kernels] hip_matmul_nbits bias launch failed: %s\n",
                hipGetErrorString(err));
        return static_cast<int>(err);
      }
    }

    return static_cast<int>(hipGetLastError());
  };

  /* -------------------------------------------------------------------
   * GEMV path with col-major data — small M, WMMA data format
   *
   * When batch==1, K%32==0, M < kWmmaMinM: internally transpose A row->col
   * and output col->row so the caller sees row-major I/O (skipped for M==1,
   * where row-major and col-major are the identical single row/column).
   * GEMV kernel runs with COL_MAJOR=true, reading zero_points as FP16
   * directly -- the only kernel variant that can, so M==1 must also take
   * this path whenever an FP16 zp buffer is actually available
   * (fp16_zp_ready above); M==1 with zp_elem_size==1 and no pre-built
   * pre_unpacked_zp_fp16 instead falls through to the row-major path below,
   * which already has the uint8 zp it needs at no extra cost.
   * ------------------------------------------------------------------- */
  /* -------------------------------------------------------------------
   * M-blocked col-major GEMV — small M (>1), WMMA data format
   *
   * Same transposes and the same fp16 zero points as the col-major path
   * below, but one block covers up to tile_m rows, so the packed weight is
   * read once per tile of rows instead of once per row. See the GEMV-M
   * autotune section for why that matters and what it costs.
   * ------------------------------------------------------------------- */
  auto run_gemv_mblocked_int4 = [&]() -> int {
    CUSTOM_KERNELS_DEBUG_LOG(
        "[custom_kernels] hip_matmul_nbits: GEMV M-blocked path M=%lld "
        "N=%lld K=%lld bs=%lld zp=%s bias=%s\n",
        (long long)M, (long long)N, (long long)K, (long long)block_size,
        zero_points ? "yes" : "null", bias ? "yes" : "null");

    int iM = static_cast<int>(M);
    int iN = static_cast<int>(N);
    int iK = static_cast<int>(K);

    _Float16* a_buf = ensureAColBuffer(iM, iK);
    auto* o_col = reinterpret_cast<__half*>(ensureOutColBuffer(iM, iN));
    if (!a_buf || !o_col) return static_cast<int>(hipErrorOutOfMemory);
    launchTranspose2DFp16(hip_stream, A, a_buf, iM, iK);
    const auto* a_col = reinterpret_cast<const __half*>(a_buf);

    const auto* b_u = static_cast<const uint8_t*>(B);
    const auto* s_h = static_cast<const __half*>(scales);
    const auto* z_u = static_cast<const uint8_t*>(zp_for_fp16_paths);
    const auto* bi_h = static_cast<const __half*>(bias);

    int cfg_id = getOrTuneGemvMConfig(hip_stream, a_col, b_u, s_h, z_u, bi_h,
                                      o_col, M, N, K, 1, block_size);
    launchGemvMConfig(cfg_id, hip_stream, a_col, b_u, s_h, z_u, bi_h, o_col,
                      M, N, K, 1, block_size);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr,
              "[custom_kernels] hip_matmul_nbits GEMV M-blocked launch "
              "failed: %s\n",
              hipGetErrorString(err));
      return static_cast<int>(err);
    }

    launchTranspose2DFp16(hip_stream, o_col, output, iN, iM);
    return static_cast<int>(hipGetLastError());
  };

  auto run_gemv_col_int4 = [&]() -> int {
    CUSTOM_KERNELS_DEBUG_LOG(
        "[custom_kernels] hip_matmul_nbits: GEMV col-major path M=%lld "
        "N=%lld K=%lld bs=%lld zp=%s bias=%s\n",
        (long long)M, (long long)N, (long long)K,
        (long long)block_size,
        zero_points ? "yes" : "null", bias ? "yes" : "null");

    int iM = static_cast<int>(M);
    int iN = static_cast<int>(N);
    int iK = static_cast<int>(K);

    // Row-major A [M, K] -> col-major (skip if M==1: row/col identical)
    const __half* a_col;
    if (M > 1) {
      _Float16* a_buf = ensureAColBuffer(iM, iK);
      if (!a_buf) return static_cast<int>(hipErrorOutOfMemory);
      launchTranspose2DFp16(hip_stream, A, a_buf, iM, iK);
      a_col = reinterpret_cast<const __half*>(a_buf);
    } else {
      a_col = static_cast<const __half*>(A);
    }

    // GEMV output to col-major scratch (skip if M==1)
    __half* o_col;
    if (M > 1) {
      o_col = reinterpret_cast<__half*>(ensureOutColBuffer(iM, iN));
      if (!o_col) return static_cast<int>(hipErrorOutOfMemory);
    } else {
      o_col = static_cast<__half*>(output);
    }

    const auto* b_u = static_cast<const uint8_t*>(B);
    const auto* s_h = static_cast<const __half*>(scales);
    const auto* z_u = static_cast<const uint8_t*>(zp_for_fp16_paths);
    const auto* b_h = static_cast<const __half*>(bias);

    int config_id = getOrTuneGemvConfig(
        hip_stream, a_col, b_u, s_h, z_u, b_h, o_col,
        M, N, K, 1, block_size, /*col_major=*/true);

    launchGemvConfig(config_id, hip_stream,
                     a_col, b_u, s_h, z_u, b_h, o_col,
                     M, N, K, 1, block_size, /*col_major=*/true);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr,
              "[custom_kernels] hip_matmul_nbits GEMV col-major launch "
              "failed: %s\n",
              hipGetErrorString(err));
      return static_cast<int>(err);
    }

    // Col-major output -> row-major (skip if M==1)
    if (M > 1) {
      launchTranspose2DFp16(hip_stream, o_col, output, iN, iM);
      err = hipGetLastError();
      if (err != hipSuccess) {
        fprintf(stderr,
                "[custom_kernels] hip_matmul_nbits GEMV out-transpose "
                "failed: %s\n",
                hipGetErrorString(err));
      }
    }
    return static_cast<int>(err);
  };

  /* -------------------------------------------------------------------
   * Tier selection between the two paths above.
   *
   * The fixed kWmmaMinM cutoff decides, which is what a lookup-mode process
   * (the default) always does. In online mode, and inside the tuned M window,
   * both families are instead timed once for this shape and the winner is
   * cached (preferWmmaTier). M == 1 belongs to neither: it takes the
   * per-row col-major GEMV directly when its zero points are already FP16
   * (just below), and otherwise falls through to the row-major GEMV, which
   * skips the transposes and the zero-point conversion entirely.
   * ------------------------------------------------------------------- */
  if (wmma_data_format && M > 1 && !hipdnn_device_is_wave64()) {
    // Which GEMV serves this M. Below the WMMA cutoff the M-blocked variant
    // reads the packed weight once per tile of rows instead of once per row,
    // which is worth 1.05x on a Qwen3-8B verify call at M=4 (99.2 -> 94.4 ms,
    // v/step 2.72 -> 2.60). Above the cutoff it is untuned territory: the
    // config table stops at tile_m=8, so the per-row path stays.
    //
    // Note this is the GEMV *candidate*, not the decision. It is what the tier
    // probe times against WMMA, so M-blocking can never make a shape slower
    // than WMMA would have been -- which matters because forcing M-blocking
    // globally used to disable tier tuning and cost 1.54x at M=8 (168 -> 259 ms).
    const bool use_mblocked = (M < kWmmaMinM) && gemvMBlockedEnabled();
    auto run_gemv = [&]() -> int {
      return use_mblocked ? run_gemv_mblocked_int4() : run_gemv_col_int4();
    };

    bool use_wmma;
    if (tier_is_tuned) {
      use_wmma = preferWmmaTier(
          hip_stream, static_cast<int>(M), static_cast<int>(N),
          static_cast<int>(K), static_cast<int>(block_size),
          zp_for_fp16_paths != nullptr, bias != nullptr, M >= kWmmaMinM,
          run_wmma_int4, run_gemv);
    } else {
      use_wmma = (M >= kWmmaMinM);
    }
    return use_wmma ? run_wmma_int4() : run_gemv();
  }

  // M == 1 with FP16 zero points already in hand. The col-major GEMV is the
  // only kernel variant that reads them directly, so it has to serve this case
  // even though M == 1 has no WMMA or M-blocked alternative to be tiered
  // against. M == 1 with uint8 zero points and no pre-built FP16 buffer is
  // deliberately not here: it falls through to the row-major kernel below,
  // which already has the uint8 zp it needs at no extra cost.
  if (wmma_data_format && M == 1 && M < kWmmaMinM && fp16_zp_ready)
    return run_gemv_col_int4();

  // M == 1 with the cutoff pinned to 1: WMMA was explicitly asked for.
  if (wmma_data_format && M >= kWmmaMinM && !hipdnn_device_is_wave64())
    return run_wmma_int4();

  /* -------------------------------------------------------------------
   * GEMV path — small M, row-major data (non-WMMA format)
   *
   * For small M (≤ kBlockDim) with row-major A and uint8 zero points.
   * On the first call for each (M,N,K,block_size) shape, all configs
   * are benchmarked and the fastest is cached for subsequent calls.
   * ------------------------------------------------------------------- */
  if (M <= kBlockDim) {
    CUSTOM_KERNELS_DEBUG_LOG(
        "[custom_kernels] hip_matmul_nbits: GEMV path M=%lld N=%lld K=%lld "
        "batch=%lld bs=%lld zp=%s bias=%s\n",
        (long long)M, (long long)N, (long long)K, (long long)batch_count,
        (long long)block_size,
        zero_points ? "yes" : "null", bias ? "yes" : "null");

    const auto* a_h = static_cast<const __half*>(A);
    const auto* b_u = static_cast<const uint8_t*>(B);
    const auto* s_h = static_cast<const __half*>(scales);
    const auto* z_u = static_cast<const uint8_t*>(zp_for_u8_paths);
    const auto* b_h = static_cast<const __half*>(bias);
    auto*       o_h = static_cast<__half*>(output);

    int config_id = getOrTuneGemvConfig(
        hip_stream, a_h, b_u, s_h, z_u, b_h, o_h,
        M, N, K, batch_count, block_size);

    launchGemvConfig(config_id, hip_stream,
                     a_h, b_u, s_h, z_u, b_h, o_h,
                     M, N, K, batch_count, block_size);

    hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
      fprintf(stderr,
              "[custom_kernels] hip_matmul_nbits GEMV launch failed: %s\n",
              hipGetErrorString(err));
    }
    return static_cast<int>(err);
  }

  /* -------------------------------------------------------------------
   * Naive fallback (row-major, batched, uint8 zero points)
   * ------------------------------------------------------------------- */
  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_matmul_nbits: naive fallback M=%lld N=%lld K=%lld "
      "batch=%lld bits=%lld bs=%lld elem=%lld zp=%s bias=%s\n",
      (long long)M, (long long)N, (long long)K, (long long)batch_count,
      (long long)bits, (long long)block_size, (long long)element_size_bytes,
      zero_points ? "yes" : "null", bias ? "yes" : "null");

  dim3 blk(kBlockDim, kBlockDim);
  dim3 grd(static_cast<unsigned>((N + kBlockDim - 1) / kBlockDim),
           static_cast<unsigned>((M + kBlockDim - 1) / kBlockDim),
           static_cast<unsigned>(batch_count));

  hipLaunchKernelGGL(
      matmul_nbits_kernel, grd, blk, 0, hip_stream,
      static_cast<const __half*>(A), static_cast<const uint8_t*>(B),
      static_cast<const __half*>(scales),
      static_cast<const uint8_t*>(zp_for_u8_paths),
      static_cast<const __half*>(bias), static_cast<__half*>(output),
      M, N, K, block_size);

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_matmul_nbits naive launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

extern "C" int hip_matmul_nbits(
    void* stream,
    const void* A,
    const void* B,
    const void* scales,
    const void* zero_points,
    const void* bias,
    void* output,
    int64_t M, int64_t N, int64_t K,
    int64_t batch_count,
    int64_t bits,
    int64_t block_size,
    int64_t element_size_bytes,
    int64_t zp_elem_size,
    const void* pre_unpacked_zp_u8,
    const void* pre_unpacked_zp_fp16) {
  return hip_matmul_nbits_with_workspace(
      stream, A, B, scales, zero_points, bias, output, M, N, K, batch_count,
      bits, block_size, element_size_bytes, zp_elem_size, pre_unpacked_zp_u8,
      pre_unpacked_zp_fp16, nullptr);
}
#endif // !defined(HIP_EP_DEVICE_ONLY)
