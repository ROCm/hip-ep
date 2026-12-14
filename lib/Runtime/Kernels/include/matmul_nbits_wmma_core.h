/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Internal packed-U4 / FP16 WMMA tile core shared by dense MatMulNBits and
 * descriptor-driven grouped/ragged kernels. This header contains device-only
 * implementation; it does not define a public ABI or launch policy.
 */

#ifndef HIPDNN_MATMUL_NBITS_WMMA_CORE_H
#define HIPDNN_MATMUL_NBITS_WMMA_CORE_H

#include "hip_arch_compat.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <type_traits>

// half16 holds one WMMA A/B fragment; its vector width matches
// HIPDNN_WMMA_FRAG_ELEMS (16 on gfx11, 8 on the gfx12-style encoding
// gfx1170/gfx12xx use -- see hip_arch_compat.h). The name is kept for
// continuity even though the width is arch-dependent.
typedef _Float16 half16 __attribute__((ext_vector_type(HIPDNN_WMMA_FRAG_ELEMS)));
typedef float    float8 __attribute__((ext_vector_type(8)));

// Explicit 8- and 16-byte vectors for the shared-memory staging. Writing the
// loads and stores through these instead of a loop over uint32_t is what makes
// the compiler emit global_load_dwordx4 / ds_read_b128 / ds_write_b128 rather
// than a sequence of narrower accesses.
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
typedef _Float16 half2v __attribute__((ext_vector_type(2)));

// Where neither WMMA builtin is available (non-RDNA3/3.5/4 arch), trap
// instead so this file still compiles and a WMMA launch on an unsupported
// arch aborts loudly rather than returning garbage.
#if !HIPDNN_HAS_WMMA
static __device__ __forceinline__ float8
hipdnn_wmma_f32_16x16x16_f16_unavailable(half16, half16, float8 c) {
  __builtin_trap();
  return c;
}
#undef HIPDNN_WMMA_F32_16X16X16_F16
#define HIPDNN_WMMA_F32_16X16X16_F16(a, b, c)                                  \
  hipdnn_wmma_f32_16x16x16_f16_unavailable((a), (b), (c))
#endif

#define WMMA_TILE 16

/* BK_IN decouples the K-step from the warp-tile shape.
 *
 * BK_T used to be forced to BM_T/(WT_M*WT_N), which is the value that makes each
 * thread stage exactly 8 B-nibbles per K-step. That coupling is what kept WT_N
 * at 2: a wider warp tile shrank BK_T below the 16 a WMMA step needs. Letting a
 * thread stage 16 or 32 nibbles instead frees the two to be chosen
 * independently, and WT_N=4 is worth having -- a K-step then issues WT_M*WT_N=8
 * WMMA per (WT_M+WT_N)=6 fragment loads instead of 4 per 4, so the LDS reads per
 * Matrix Core op drop by a quarter. */
/* BITS = 2 reads 2-bit packed weights (four per byte, element i at bits 2i of
 * its little-endian word); everything after the dequant is shared.
 * ZEROS_PACKED (with ZEROS_U8) reads the ONNX zero-point layout instead of one
 * byte per group: BITS bits per group, rows of ceil(num_groups_k*BITS/8)
 * bytes. */
template <int BM_T, int BN_T, int WT_M, int WT_N, bool USE_ZEROS,
          bool BOUNDS_CHECK = false, bool FUSED_DQ = true,
          int BK_IN = BM_T / (WT_M * WT_N), bool ZEROS_U8 = false,
          bool ADD_BIAS = false, bool EXPLICIT_TILE = false,
          bool CHECK_K_TAIL = false, bool RUNTIME_OPTIONAL = false,
          int BITS = 4, bool ZEROS_PACKED = false>
__device__ __forceinline__
void GemmFp16U4Impl(
    int M, int N, int K,
    const _Float16* __restrict__ A, int lda,
    const void* __restrict__ B_data,
    const _Float16* __restrict__ scales,
    const void* __restrict__ zeros,
    int group_size, int num_groups_k,
    _Float16* __restrict__ C, int ldc,
    int swizzle_n = 4,
    /* Bytes between B rows. 0 derives the arrival stride,
     * num_groups_k * (group_size/2); a larger value reads a buffer whose rows
     * were padded to break cache-set aliasing.
     *
     * Runtime rather than a template parameter so one set of instantiations
     * serves both layouts and the autotuner stays free to pick any tile for a
     * padded buffer. As a template parameter it would multiply the
     * instantiation count of every tile shape. */
    int b_row_bytes = 0,
    /* Descriptor-driven callers supply an explicit output tile and optional
     * gather map. Dense MatMulNBits leaves EXPLICIT_TILE=false, so its original
     * blockIdx/swizzle mapping is compiled unchanged. */
    int tile_row0 = 0, int tile_col0 = 0, int tile_rows = BM_T,
    const int32_t* __restrict__ a_row_ids = nullptr,
    const _Float16* __restrict__ output_bias = nullptr)
{
    constexpr int WM_L   = BM_T / (WT_M * 16);
    constexpr int WN_L   = BN_T / (WT_N * 16);
    constexpr int THR_L  = WM_L * WN_L * 32;
    constexpr int BK_T   = BK_IN;

    /* The LDS row stride is padded to a multiple of 8 halfs (16 B), not to the
     * 2 halfs that would be enough to break bank conflicts.
     *
     * With a 4-byte-aligned stride the WMMA fragment reads are not provably
     * 16-byte aligned, so the compiler cannot use ds_read_b128 and falls back to
     * two ds_load_2addr_b32 per 8 dwords. That doubles the LDS instruction count
     * and, because the b64 form only carries 8-bit element offsets, forces a
     * v_add_nc_u32 per address once the tile is bigger than ~1 KB: 32 LDS reads
     * plus 22 address adds per K-step in the 128x256 tile, against 16 reads and
     * no adds after this change (the b128 form has a 16-bit byte offset).
     *
     * BK_T+8 stays conflict-free for every BK_T the config table uses: the dword
     * row stride is then 12, 20 or 36, and 8 consecutive lanes reading 4 dwords
     * each cover 32 distinct banks in all three cases. */
    constexpr int PAD_K   = 8;
    constexpr int K_STR   = BK_T + PAD_K;
    constexpr int K_STEPS = BK_T / WMMA_TILE;
    /* K-step order of the fenced dense loop (see there) for the two WT2x4 tiles,
     * whose LLVM 121a4fbc schedule lost against ROCm 7.16 (a2529029).
     * kWide24: 512-thread 128x256 WT2x4 tile; kNarrow24: 256-thread 128x128 WT2x4.
     * kPackInBranch: pack the quant-group constants in the group branch, as the
     *   original source does: the branch then waits for the scale load and, with
     *   vmcnt counting in issue order, for the K-step's own A/B prefetch. The
     *   WT4x4/WT4x2 tiles, and the full zero-point 128x256 / symmetric 128x128
     *   WT2x4 tiles; other fenced tiles defer the packing to the dequant.
     * kMidStepWait: the 128x256 WT2x4 tile waits for the prefetch after the
     *   first K sub-step's WMMA (on GS > BK steps that skip the group branch).
     * kPinnedDequant: full zero-point 128x256 WT2x4 tiles dequantize B word w
     *   right before streamed row R - B_U32 + w (between the last WMMA rows,
     *   where ROCm 7.16 put it) and store the next tile after all WMMA.
     * kPinnedUnpiped: full symmetric 128x128 WT2x4 tiles keep the computeWMMA
     *   order (B fragments of a sub-step, then the A rows) and dequantize word 0
     *   before the last A row and the rest after its WT_N/2-th WMMA (7.16 order). */
    constexpr bool kWide24   = WT_M == 2 && WT_N == 4 && THR_L >= 512;
    constexpr bool kNarrow24 = WT_M == 2 && WT_N == 4 && THR_L < 512;
    constexpr bool kPinnedDequant = kWide24 && USE_ZEROS && !BOUNDS_CHECK;
    constexpr bool kPinnedUnpiped = kNarrow24 && !USE_ZEROS && !BOUNDS_CHECK;
    constexpr bool kPackInBranch  = (WT_M == 4 && (WT_N == 4 || WT_N == 2)) ||
                                    kPinnedDequant || kPinnedUnpiped;
    /* Unchecked symmetric WT2x2 tiles with a single 16-deep sub-step (64x64 /
     * 64x128 BK16) keep the K-step's WMMA ahead of the dequant: with only the
     * dequant fence, LLVM 121a4fbc moved the WMMA behind the dequant VALU and
     * so behind the prefetch's global wait (1.06x 7.16 at M64 K12288 N4096
     * GS32). ROCm 7.16's dequant-first order fixed that row but cost the short-K
     * rows of the same tiles up to 1.06x. */
    constexpr bool kSingleStep22 = WT_M == 2 && WT_N == 2 && K_STEPS == 1 &&
                                   !USE_ZEROS && !BOUNDS_CHECK;
    constexpr bool kMidStepWait   = kWide24;

    /* A staging: one thread moves A_CH *contiguous* halfs of a single row, so
     * the tile costs one global load and one LDS store per chunk. The previous
     * scheme moved two halfs from each of two rows, which is the same bytes in
     * four instructions instead of one. */
    constexpr int A_HPT = (BM_T * BK_T) / THR_L;
    constexpr int A_CH  = (A_HPT >= 8) ? 8 : 4;
    constexpr int A_NCH = A_HPT / A_CH;
    constexpr int A_ROW_SPLIT = BK_T / A_CH;

    /* B staging: B_NPT nibbles (B_U32 packed words) per thread, all contiguous
     * in k, so B_TPR threads cover one B row. */
    constexpr int B_NPT = (BN_T * BK_T) / THR_L;
    constexpr int B_U32 = B_NPT / 8;
    constexpr int B_TPR = BK_T / B_NPT;
    static_assert(BITS == 4 || BITS == 2, "4- or 2-bit packed weights");
    /* Packed bytes and 32-bit words this thread loads per K-step; the
     * dequantized tile is always B_NPT halfs (B_U32 16-byte vectors). */
    constexpr int B_BYTES = B_NPT * BITS / 8;
    constexpr int B_W     = (B_BYTES + 3) / 4;
    constexpr int B_EPW   = 32 / BITS;

    static_assert(A_NCH >= 1, "A_NCH must be >= 1");
    static_assert(A_HPT % A_CH == 0, "A_HPT must be a multiple of A_CH");
    static_assert(BK_T % A_CH == 0, "BK_T must be a multiple of A_CH");
    static_assert(BK_T % WMMA_TILE == 0, "BK_T must be a multiple of 16");
    static_assert((K_STR * 2) % 16 == 0, "LDS row stride must be 16B aligned");
    static_assert(B_NPT >= 8 && B_NPT % 8 == 0, "B_NPT must be a multiple of 8");
    static_assert(B_U32 <= 4, "B_NPT must not exceed 32 nibbles per thread");
    static_assert(B_TPR * B_NPT == BK_T, "B_TPR must tile BK_T exactly");
    static_assert(THR_L == BN_T * B_TPR, "B staging must use every thread once");

    __shared__ __align__(16) _Float16 smA[2][BM_T][K_STR];
    __shared__ __align__(16) _Float16 smB[2][BN_T][K_STR];
    /* A double-buffer stage is named either by its 0/1 index (plain K loop)
     * or by a pair of row pointers (fenced K loop, see there). The accessors
     * keep the index form's address expression unchanged. */
    using StageRows = _Float16 (*)[K_STR];
    struct StagePtrs { StageRows a, b; };
    /* A stage named by its byte offsets from stage 0 (pipelined K loop, see
     * there): the per-lane addresses stay loop invariant and each K-step adds
     * a wave-uniform offset. */
    struct StageOff { unsigned a, b; };
    auto stageA = [&](auto stage, int r, int c) __attribute__((always_inline)) {
        if constexpr (std::is_same_v<decltype(stage), StagePtrs>)
            return &stage.a[r][c];
        else if constexpr (std::is_same_v<decltype(stage), StageOff>)
            return reinterpret_cast<_Float16*>(
                reinterpret_cast<char*>(&smA[0][r][c]) + stage.a);
        else
            return &smA[stage][r][c];
    };
    auto stageB = [&](auto stage, int r, int c) __attribute__((always_inline)) {
        if constexpr (std::is_same_v<decltype(stage), StagePtrs>)
            return &stage.b[r][c];
        else if constexpr (std::is_same_v<decltype(stage), StageOff>)
            return reinterpret_cast<_Float16*>(
                reinterpret_cast<char*>(&smB[0][r][c]) + stage.b);
        else
            return &smB[stage][r][c];
    };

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
    int row0;
    int col0;
    if constexpr (EXPLICIT_TILE) {
        row0 = tile_row0;
        col0 = tile_col0;
    } else {
        const int n_tiles  = gridDim.x;
        const int m_tiles  = gridDim.y;
        int by, bx;
        if (swizzle_n <= 1) {
            // Direct mapping is used by ragged grouped WMMA: its launcher can
            // then reject blockIdx.y tiles beyond each expert's row count before
            // entering the expensive K loop.
            by = static_cast<int>(blockIdx.y);
            bx = static_cast<int>(blockIdx.x);
        } else {
            const int block_id = blockIdx.y * n_tiles + blockIdx.x;
            const int sw          = (n_tiles >= swizzle_n) ? swizzle_n : n_tiles;
            const int main_cols   = (n_tiles / sw) * sw;
            const int main_blocks = main_cols * m_tiles;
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
        }
        row0 = by * BM_T;
        col0 = bx * BN_T;
    }

    constexpr int B_COL_SHIFT = __builtin_ctz(B_TPR);
    const int b_col       = tid >> B_COL_SHIFT;
    const int b_k8        = (tid & (B_TPR - 1)) * B_NPT;
    const int b_n_g_raw   = col0 + b_col;
    const bool b_valid    = BOUNDS_CHECK ? (b_n_g_raw < N) : true;
    const int b_n_g       = (BOUNDS_CHECK && !b_valid) ? 0 : b_n_g_raw;

    /* Running source pointers.
     *
     * The K-loop used to rebuild every address from (row, t, k), which the
     * compiler turns into a sign-extend / shift / 64-bit add chain: ~10 VALU ops
     * per K-step for A alone. Advancing a pointer by one K-step is two.
     *
     * B_packed rows are padded to num_groups_k * (group_size/2) bytes (ONNX
     * MatMulNBits blob layout -- the last group is padded to a full group_size
     * even when K % group_size != 0), NOT a plain K/2 bytes/row; see the
     * row-stride comment on matmul_nbits_gemv_kernel's b_base_arr. Within a row
     * the nibbles are still packed compactly from k=0 (only the tail beyond K is
     * padding), so the intra-row byte offset (b_k8 >> 1) and the per-K-step
     * advance below are unaffected -- only the per-row stride changes.  */
    [[maybe_unused]] const unsigned char* b_src_u4 = nullptr;
    [[maybe_unused]] const _Float16*      b_src_fp = nullptr;
    [[maybe_unused]] const _Float16*      s_src    = nullptr;
    [[maybe_unused]] const _Float16*      z_src_f16 = nullptr;
    [[maybe_unused]] const uint8_t*       z_src_u8  = nullptr;
    if constexpr (FUSED_DQ) {
        // 0 means the arrival layout, whose stride carries the ONNX group
        // padding described above; a repacked buffer passes its own.
        // Shifts, not "/ 8": a signed division adds a rounding fix-up the
        // 4-bit kernels never had.
        const int row_bytes =
            b_row_bytes ? b_row_bytes : (num_groups_k * ((group_size * BITS) >> 3));
        b_src_u4 = static_cast<const unsigned char*>(B_data) +
                   (static_cast<size_t>(b_n_g) * row_bytes + ((b_k8 * BITS) >> 3));
        s_src = scales + static_cast<size_t>(b_n_g) * num_groups_k;
        if constexpr (USE_ZEROS) {
            if constexpr (ZEROS_U8 && ZEROS_PACKED) {
                const int z_row_bytes = (num_groups_k * BITS + 7) >> 3;
                if (!RUNTIME_OPTIONAL || zeros)
                    z_src_u8 = static_cast<const uint8_t*>(zeros) +
                               static_cast<size_t>(b_n_g) * z_row_bytes;
            } else if constexpr (ZEROS_U8) {
                if constexpr (RUNTIME_OPTIONAL) {
                    if (zeros)
                        z_src_u8 = static_cast<const uint8_t*>(zeros) +
                                   static_cast<size_t>(b_n_g) * num_groups_k;
                } else {
                    z_src_u8 = static_cast<const uint8_t*>(zeros) +
                               static_cast<size_t>(b_n_g) * num_groups_k;
                }
            } else {
                if constexpr (RUNTIME_OPTIONAL) {
                    if (zeros)
                        z_src_f16 = static_cast<const _Float16*>(zeros) +
                                    static_cast<size_t>(b_n_g) * num_groups_k;
                } else {
                    z_src_f16 = static_cast<const _Float16*>(zeros) +
                                static_cast<size_t>(b_n_g) * num_groups_k;
                }
            }
        }
    } else {
        b_src_fp = static_cast<const _Float16*>(B_data) +
                   (static_cast<size_t>(b_n_g) * K + b_k8);
    }

    int              a_row[A_NCH];
    int              a_koff[A_NCH];
    bool             a_valid[A_NCH];
    const _Float16*  a_src[A_NCH];
#pragma unroll
    for (int c = 0; c < A_NCH; c++) {
        const int idx = tid + c * THR_L;
        a_row[c]      = idx / A_ROW_SPLIT;
        a_koff[c]     = (idx % A_ROW_SPLIT) * A_CH;
        const int logical_row = row0 + a_row[c];
        a_valid[c] = logical_row < M;
        if constexpr (EXPLICIT_TILE)
            a_valid[c] = a_valid[c] && a_row[c] < tile_rows;
        int source_row = a_valid[c] ? logical_row : 0;
        if (a_valid[c] && a_row_ids)
            source_row = a_row_ids[logical_row];
        a_src[c] = A + static_cast<size_t>(source_row) * lda + a_koff[c];
    }

    float8 acc[WT_M][WT_N];
#pragma unroll
    for(int i = 0; i < WT_M; i++)
#pragma unroll
        for(int j = 0; j < WT_N; j++)
#pragma unroll
            for(int e = 0; e < 8; e++)
                acc[i][j][e] = 0.0f;

    /* --- Register-prefetch pipeline: split load from dequant+store ---
     *
     * issueLoads(t): fire off global memory reads into registers (non-blocking).
     * storeToShared(buf): dequant B in registers, write A & B to smem.
     *
     * The K-loop interleaves: issueLoads → computeWMMA → storeToShared → sync
     * so that global loads overlap with Matrix Core WMMA execution.
     */

    uint32_t pf_a[A_NCH][A_CH / 2];
    [[maybe_unused]] uint32_t pf_b4[B_W] = {};
    [[maybe_unused]] u32x4    pf_bfp[B_U32] = {};

    /* Quant-group state.
     *
     * grp_k_end is the first k beyond the group whose scale/zero is currently
     * held in s_pk / bias_pk. k advances monotonically, so the group index is
     * carried across K-steps rather than recomputed: `(t + b_k8) / group_size`
     * with a runtime group_size expands into a ~13-instruction division
     * sequence on every K-step.
     *
     * s_pk and bias_pk hold the group constants pre-broadcast into both halves
     * of a 32-bit register so the dequant can use v_pk_* packed math directly. */
    /* Dense fused full tiles take the fenced/pipelined K loop below; the
     * predicate is needed here already because those tiles also defer the
     * quant-group constant packing (see loadGroupConstants). */
    constexpr bool kFencedLoop = !HIPDNN_WMMA_GFX12 && FUSED_DQ &&
                                 /* Symmetric full WT2x2 tiles with two sub-steps and at most
                                  * 512 threads keep the compiler's own loop: their stock
                                  * LLVM 121a4fbc code did not regress, and the fenced order
                                  * stored the next tile after the last WMMA pair. */
                                 !(!USE_ZEROS && !BOUNDS_CHECK && WT_M == 2 && WT_N == 2 &&
                                   K_STEPS >= 2 && THR_L <= 512) &&
                                 !EXPLICIT_TILE &&
                                 !CHECK_K_TAIL && !RUNTIME_OPTIONAL &&
                                 WT_M >= 2 && WT_N >= 2;
    [[maybe_unused]] int      grp_cur   = 0;
    [[maybe_unused]] int      grp_k_end = 0;
    [[maybe_unused]] uint32_t s_pk      = 0;
    [[maybe_unused]] uint32_t bias_pk   = 0;
    [[maybe_unused]] uint32_t zp_u4     = BITS == 2 ? 2 : 8;

    // fp16 1024.0. OR-ing a 4-bit value into the mantissa of 1024.0 yields
    // exactly 1024+q, which is the integer-to-fp16 conversion without any
    // v_cvt: see the dequant in storeToShared.
    constexpr uint32_t kMagicPk = 0x64006400u;

    /* Fenced tiles only load the raw group scale/zero point when the group
     * changes and pack them into s_pk/bias_pk at the dequant (packGroup).
     * Packing them right after the load, inside the group-change branch,
     * makes the K-step wait there for the scale load -- and, with vmcnt
     * counting loads in order, for the K-step's own A/B prefetch -- before
     * any Matrix Core work is issued. With group_size == BK (GS32 on the
     * BK=32 tiles) the group changes on every K-step, so every K-step paid
     * the full global-memory latency up front. Deferred, the wait lands at
     * the dequant, behind the K-step's WMMA, like the prefetch's own wait. */
    [[maybe_unused]] _Float16 grp_s16 = (_Float16)0;
    [[maybe_unused]] _Float16 grp_zp  = (_Float16)8;
    auto packGroup = [&]() __attribute__((always_inline))
    {
        if constexpr (USE_ZEROS && ZEROS_U8)
            grp_zp = static_cast<_Float16>(zp_u4);
        const _Float16 bias = -((_Float16)1024 + grp_zp);
        const uint16_t s_bits = __builtin_bit_cast(uint16_t, grp_s16);
        const uint16_t b_bits = __builtin_bit_cast(uint16_t, bias);
        s_pk    = (uint32_t(s_bits) << 16) | s_bits;
        bias_pk = (uint32_t(b_bits) << 16) | b_bits;
    };
    auto loadGroupConstants = [&](int grp) __attribute__((always_inline))
    {
        if constexpr (kFencedLoop && !kPackInBranch) {
            grp_s16 = s_src[grp];
            if constexpr (USE_ZEROS) {
                if constexpr (ZEROS_U8)
                    zp_u4 = z_src_u8[grp];
                else
                    grp_zp = z_src_f16[grp];
            }
            return;
        }
        const _Float16 s16 = s_src[grp];
        // Subtracting (1024 + zp) from (1024 + q) is exact in fp16 -- both
        // operands and the result are exactly representable -- so the magic-bias
        // conversion loses no accuracy. Folding it into the scale instead
        // (fma(1024+q, s, -(1024+zp)*s)) would not: the fp16 constant
        // -(1024+zp)*s carries a rounding error of half an ULP at magnitude
        // ~1024*s, which is a few percent of the (q-zp)*s result.
        _Float16 zp = (_Float16)(BITS == 2 ? 2 : 8);
        if constexpr (USE_ZEROS) {
            if constexpr (ZEROS_U8 && ZEROS_PACKED) {
                if (!RUNTIME_OPTIONAL || z_src_u8) {
                    zp_u4 = (z_src_u8[(grp * BITS) >> 3] >> ((grp * BITS) & 7)) &
                            ((1u << BITS) - 1u);
                    zp = static_cast<_Float16>(zp_u4);
                }
            } else if constexpr (ZEROS_U8) {
                if constexpr (RUNTIME_OPTIONAL) {
                    if (z_src_u8) {
                        zp_u4 = z_src_u8[grp];
                        zp = static_cast<_Float16>(zp_u4);
                    }
                } else {
                    zp_u4 = z_src_u8[grp];
                    zp = static_cast<_Float16>(zp_u4);
                }
            } else {
                if constexpr (RUNTIME_OPTIONAL) {
                    if (z_src_f16) zp = z_src_f16[grp];
                } else {
                    zp = z_src_f16[grp];
                }
            }
        }
        const _Float16 bias = -((_Float16)1024 + zp);
        const uint16_t s_bits = __builtin_bit_cast(uint16_t, s16);
        const uint16_t b_bits = __builtin_bit_cast(uint16_t, bias);
        s_pk    = (uint32_t(s_bits) << 16) | s_bits;
        bias_pk = (uint32_t(b_bits) << 16) | b_bits;
    };

    if constexpr (FUSED_DQ) {
        if (b_valid) {
            grp_cur   = b_k8 / group_size;
            grp_k_end = (grp_cur + 1) * group_size;
            loadGroupConstants(grp_cur);
        }
    }

    auto issueLoads = [&](int k_abs) __attribute__((always_inline))
    {
#pragma unroll
        for(int c = 0; c < A_NCH; c++)
        {
            const bool ok = BOUNDS_CHECK ? a_valid[c] : true;
            const int tile_k = k_abs - b_k8;
            const int a_k = tile_k + a_koff[c];
            const bool full_k = CHECK_K_TAIL ? (a_k + A_CH <= K) : true;
            if (ok && full_k) {
                if constexpr (A_CH == 8)
                    *reinterpret_cast<u32x4*>(pf_a[c]) =
                        *reinterpret_cast<const u32x4*>(a_src[c]);
                else
                    *reinterpret_cast<u32x2*>(pf_a[c]) =
                        *reinterpret_cast<const u32x2*>(a_src[c]);
            } else {
#pragma unroll
                for (int e = 0; e < A_CH / 2; e++) pf_a[c][e] = 0;
                if constexpr (CHECK_K_TAIL) {
                    if (ok && a_k < K) {
                        _Float16* tail = reinterpret_cast<_Float16*>(pf_a[c]);
#pragma unroll
                        for (int e = 0; e < A_CH; e++)
                            if (a_k + e < K) tail[e] = a_src[c][e];
                    }
                }
            }
            a_src[c] += BK_T;
        }

        if (b_valid) {
            if constexpr (FUSED_DQ) {
                if constexpr (B_BYTES == 2)
                    pf_b4[0] = *reinterpret_cast<const uint16_t*>(b_src_u4);
                else if constexpr (B_BYTES == 4)
                    pf_b4[0] = *reinterpret_cast<const uint32_t*>(b_src_u4);
                else if constexpr (B_BYTES == 8)
                    *reinterpret_cast<u32x2*>(pf_b4) =
                        *reinterpret_cast<const u32x2*>(b_src_u4);
                else
                    *reinterpret_cast<u32x4*>(pf_b4) =
                        *reinterpret_cast<const u32x4*>(b_src_u4);
                b_src_u4 += BK_T * BITS / 8;
                // This thread's B_NPT nibbles are contiguous in k starting at a
                // multiple of B_NPT, and group_size is a power of two >= 16 >=
                // B_NPT for every config that sets B_NPT > 8, so they share one
                // quant group. The loop form (rather than a single compare)
                // covers BK_T > group_size, where one K-step spans several
                // groups: the 128x32 WT2x1 tile has BK_T=64 and would otherwise
                // decode the upper half with a stale scale.
                if (__builtin_expect(k_abs >= grp_k_end, 0)) {
                    do {
                        grp_cur++;
                        grp_k_end += group_size;
                    } while (k_abs >= grp_k_end);
                    loadGroupConstants(grp_cur);
                }
                if constexpr (CHECK_K_TAIL) {
                    if (__builtin_expect(k_abs + B_NPT > K, 0)) {
                        // Elements past K decode to the zero point, i.e. 0.
                        const uint32_t zp_word =
                            zp_u4 * (BITS == 2 ? 0x55555555u : 0x11111111u);
#pragma unroll
                        for (int w = 0; w < B_W; w++) {
                            int valid = K - (k_abs + w * B_EPW);
                            valid = valid < 0 ? 0 : (valid > B_EPW ? B_EPW : valid);
                            const uint32_t keep =
                                valid == B_EPW ? 0xffffffffu :
                                (valid == 0 ? 0u : ((1u << (valid * BITS)) - 1u));
                            pf_b4[w] = (pf_b4[w] & keep) |
                                        (zp_word & ~keep);
                        }
                    }
                }
            } else {
#pragma unroll
                for (int w = 0; w < B_U32; w++)
                    pf_bfp[w] = reinterpret_cast<const u32x4*>(b_src_fp)[w];
                b_src_fp += BK_T;
            }
        }
    };

    auto storeToShared = [&](auto buf) __attribute__((always_inline))
    {
        if (b_valid) {
            if constexpr (FUSED_DQ) {
                if constexpr (kFencedLoop && !kPackInBranch) packGroup();
                /* uint4 -> fp16 without a single v_cvt.
                 *
                 * OR-ing a nibble into the mantissa of fp16 1024.0 gives exactly
                 * 1024+q, and v_perm_b32 places two nibbles into the low bytes
                 * of the two 16-bit lanes in one instruction. Per 8 weights that
                 * is 3 mask ops + 4 perms + 4 ORs + 4 pk_add + 4 pk_mul, against
                 * 8 extracts + 8 v_cvt_f32_ubyte0 + 8 v_cvt_f16_f32 + 4 packs +
                 * 4 pk_fma for the arithmetic conversion the compiler generates
                 * from static_cast<_Float16>(unsigned). */
                const half2v bias2 = __builtin_bit_cast(half2v, bias_pk);
                const half2v scale2 = __builtin_bit_cast(half2v, s_pk);
                if constexpr (BITS == 2) {
                    /* Same magic-bias conversion. A word holds q0..q15;
                     * masking its four 2-bit lanes of every byte gives
                     * {q0,q4,q8,q12}, {q1,q5,..}, {q2,q6,..}, {q3,q7,..}, and
                     * v_perm pairs them back into k order. */
#pragma unroll
                    for (int v = 0; v < B_U32; v++) {
                        const uint32_t packed = pf_b4[v / 2];
                        const uint32_t q0 = packed & 0x03030303u;
                        const uint32_t q1 = (packed >> 2) & 0x03030303u;
                        const uint32_t q2 = (packed >> 4) & 0x03030303u;
                        const uint32_t q3 = (packed >> 6) & 0x03030303u;
                        // Bytes 0-1 of the four lanes feed halfs 0-7, bytes 2-3
                        // halfs 8-15; only the data selectors move (0x0C is a
                        // literal zero, 0x0D and above a literal 0xFF).
                        const uint32_t b = (v & 1) ? 0x00020002u : 0u;
                        u32x4 raw;
                        raw[0] = __builtin_amdgcn_perm(q1, q0, 0x0C040C00u + b);
                        raw[1] = __builtin_amdgcn_perm(q3, q2, 0x0C040C00u + b);
                        raw[2] = __builtin_amdgcn_perm(q1, q0, 0x0C050C01u + b);
                        raw[3] = __builtin_amdgcn_perm(q3, q2, 0x0C050C01u + b);
                        u32x4 out;
#pragma unroll
                        for (int i = 0; i < 4; i++) {
                            const half2v q =
                                __builtin_bit_cast(half2v, raw[i] | kMagicPk);
                            out[i] = __builtin_bit_cast(uint32_t, (q + bias2) * scale2);
                        }
                        reinterpret_cast<u32x4*>(&smB[buf][b_col][b_k8])[v] = out;
                    }
                } else {
#pragma unroll
                for (int w = 0; w < B_U32; w++) {
                    const uint32_t packed = pf_b4[w];
                    const uint32_t lo = packed & 0x0F0F0F0Fu;         // q0 q2 q4 q6
                    const uint32_t hi = (packed >> 4) & 0x0F0F0F0Fu;  // q1 q3 q5 q7
                    u32x4 raw;
                    // Selector byte i picks byte i of {hi, lo} for output byte i:
                    // 0..3 are lo's bytes, 4..7 are hi's, 0x0C is a literal zero.
                    raw[0] = __builtin_amdgcn_perm(hi, lo, 0x0C040C00u);
                    raw[1] = __builtin_amdgcn_perm(hi, lo, 0x0C050C01u);
                    raw[2] = __builtin_amdgcn_perm(hi, lo, 0x0C060C02u);
                    raw[3] = __builtin_amdgcn_perm(hi, lo, 0x0C070C03u);
                    u32x4 out;
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const half2v q =
                            __builtin_bit_cast(half2v, raw[i] | kMagicPk);
                        out[i] = __builtin_bit_cast(uint32_t, (q + bias2) * scale2);
                    }
                    reinterpret_cast<u32x4*>(stageB(buf, b_col, b_k8))[w] = out;
                }
                }
            } else {
#pragma unroll
                for (int w = 0; w < B_U32; w++)
                    reinterpret_cast<u32x4*>(stageB(buf, b_col, b_k8))[w] = pf_bfp[w];
            }
        } else {
            const u32x4 zero4 = {0, 0, 0, 0};
#pragma unroll
            for (int w = 0; w < B_U32; w++)
                reinterpret_cast<u32x4*>(stageB(buf, b_col, b_k8))[w] = zero4;
        }

#pragma unroll
        for(int c = 0; c < A_NCH; c++)
        {
            _Float16* dst = stageA(buf, a_row[c], a_koff[c]);
            if constexpr (A_CH == 8)
                *reinterpret_cast<u32x4*>(dst) = *reinterpret_cast<const u32x4*>(pf_a[c]);
            else
                *reinterpret_cast<u32x2*>(dst) = *reinterpret_cast<const u32x2*>(pf_a[c]);
        }
    };

    // ks_begin/ks_end let the caller run the K-step's WMMA in two pieces and put
    // the shared-memory store for the *next* tile between them.
    //
    // Which operand is held for the whole K sub-step and which one is streamed
    // decides the live fragment set: holding all WT_N B fragments and streaming A
    // keeps WT_N + 1 fragments live, holding the WT_M A fragments and streaming B
    // keeps WT_M + 1. Each is 8 VGPRs on gfx11 (a half16 per lane); the LDS reads
    // and the WMMA count are the same either way.
    //
    // The 512-thread WT2x4 tile (128x256) streams B when the target's register
    // file is 1024 VGPRs (gfx11-generic, the binary gfx1150/1151/1152 run, and
    // gfx1150/1152 builds). waves_per_eu(8) at 512 threads is a 128-VGPR budget
    // there, and holding the four B fragments needs ~145 next to the 64
    // accumulator VGPRs: ROCm 7.14 spilled 3 values (16-44 bytes of scratch per
    // lane), 7.16 spilled 138 and reloaded six of the eight accumulator tiles
    // from scratch on every K-step (3.5-4x slower). Streaming B (40 -> 24
    // fragment VGPRs) fits it in 125-128 with no scratch on both compilers and
    // keeps two workgroups per WGP. A 1536-VGPR target (a gfx1151 build) has a
    // 192 budget and keeps holding B. The 256-thread WT2x4 tile keeps holding B
    // everywhere: its budget is 160 and streaming cost it 2-4% (fewer
    // independent WMMAs per fragment read). So does gfx1170: its gfx12-style
    // fragments are 4 VGPRs, holding B fits in 116-120 with no scratch, and
    // streaming measured up to 4% slower there.
    constexpr bool kStreamB = !HIPDNN_WMMA_GFX12 && (WT_N > WT_M) &&
                              (THR_L >= 512) && (HIPDNN_VGPRS_PER_SIMD < 1536);
    auto computeWMMA = [&](auto buf, int ks_begin, int ks_end)
        __attribute__((always_inline))
    {
#pragma unroll
        for(int ks = ks_begin; ks < ks_end; ks++)
        {
            const int k_off = hipdnn_wmma_k_off(sub);
            if constexpr (kStreamB) {
                half16 a_frag[WT_M];
#pragma unroll
                for(int wm = 0; wm < WT_M; wm++)
                {
                    int moff         = (wrow * WT_M + wm) * WMMA_TILE;
                    u32x4* dst       = reinterpret_cast<u32x4*>(&a_frag[wm]);
                    const u32x4* src = reinterpret_cast<const u32x4*>(
                        stageA(buf, moff + lane, ks * WMMA_TILE + k_off));
#pragma unroll
                    for(int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 8; i++)
                        dst[i] = src[i];
                }
#pragma unroll
                for(int wn = 0; wn < WT_N; wn++)
                {
                    int noff         = (wcol * WT_N + wn) * WMMA_TILE;
                    half16 b_frag;
                    u32x4* dst       = reinterpret_cast<u32x4*>(&b_frag);
                    const u32x4* src = reinterpret_cast<const u32x4*>(
                        stageB(buf, noff + lane, ks * WMMA_TILE + k_off));
#pragma unroll
                    for(int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 8; i++)
                        dst[i] = src[i];
#pragma unroll
                    for(int wm = 0; wm < WT_M; wm++)
                        acc[wm][wn] = HIPDNN_WMMA_F32_16X16X16_F16(
                            a_frag[wm], b_frag, acc[wm][wn]);
                }
            } else {
            // 16-byte vector reads: a half16 fragment is two ds_read_b128, which
            // the padded row stride above makes legal.
            half16 b_frag[WT_N];
#pragma unroll
            for(int wn = 0; wn < WT_N; wn++)
            {
                int noff            = (wcol * WT_N + wn) * WMMA_TILE;
                u32x4* dst          = reinterpret_cast<u32x4*>(&b_frag[wn]);
                const u32x4* src    = reinterpret_cast<const u32x4*>(
                    stageB(buf, noff + lane, ks * WMMA_TILE + k_off));
#pragma unroll
                for(int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 8; i++)
                    dst[i] = src[i];
            }
#pragma unroll
            for(int wm = 0; wm < WT_M; wm++)
            {
                int moff            = (wrow * WT_M + wm) * WMMA_TILE;
                half16 a_frag;
                u32x4* dst          = reinterpret_cast<u32x4*>(&a_frag);
                const u32x4* src    = reinterpret_cast<const u32x4*>(
                    stageA(buf, moff + lane, ks * WMMA_TILE + k_off));
#pragma unroll
                for(int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 8; i++)
                    dst[i] = src[i];

#pragma unroll
                for(int wn = 0; wn < WT_N; wn++)
                    acc[wm][wn] = HIPDNN_WMMA_F32_16X16X16_F16(
                        a_frag, b_frag[wn], acc[wm][wn]);
            }
            }
        }
    };

    /* Plain-GEMM split (full plain tiles with the prefetch fence and two or
     * more K sub-steps; the single-sub-step 64-row tiles keep the stock order,
     * where the split measured up to 1.08x): the last sub-step reads
     * all of its fragments, issues the WMMA of rows 0..WT_M-2, then runs
     * mid() (the next tile's LDS store) and only then the last row's WMMA,
     * so the store's latency overlaps Matrix Core work as with ROCm 7.16. */
    auto computeSplitLast = [&](auto buf, auto&& mid) __attribute__((always_inline))
    {
        if constexpr (K_STEPS > 1) computeWMMA(buf, 0, K_STEPS - 1);
        constexpr int ks = K_STEPS - 1;
        const int k_off = hipdnn_wmma_k_off(sub);
        half16 b_frag[WT_N];
        half16 a_frag[WT_M];
#pragma unroll
        for(int wn = 0; wn < WT_N; wn++) {
            int noff = (wcol * WT_N + wn) * WMMA_TILE;
            u32x4* dst = reinterpret_cast<u32x4*>(&b_frag[wn]);
            const u32x4* src = reinterpret_cast<const u32x4*>(stageB(buf, noff + lane, ks * WMMA_TILE + k_off));
#pragma unroll
            for(int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 8; i++) dst[i] = src[i];
        }
#pragma unroll
        for(int wm = 0; wm < WT_M; wm++) {
            int moff = (wrow * WT_M + wm) * WMMA_TILE;
            u32x4* dst = reinterpret_cast<u32x4*>(&a_frag[wm]);
            const u32x4* src = reinterpret_cast<const u32x4*>(stageA(buf, moff + lane, ks * WMMA_TILE + k_off));
#pragma unroll
            for(int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 8; i++) dst[i] = src[i];
        }
#pragma unroll
        for(int wm = 0; wm < WT_M - 1; wm++)
#pragma unroll
            for(int wn = 0; wn < WT_N; wn++)
                acc[wm][wn] = HIPDNN_WMMA_F32_16X16X16_F16(a_frag[wm], b_frag[wn], acc[wm][wn]);
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
        __builtin_amdgcn_sched_barrier(0);
#endif
        mid();
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
        __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
        for(int wn = 0; wn < WT_N; wn++)
            acc[WT_M - 1][wn] = HIPDNN_WMMA_F32_16X16X16_F16(a_frag[WT_M - 1], b_frag[wn], acc[WT_M - 1][wn]);
    };

    /* Pipelined fragment schedule (fenced K loop with K_STEPS >= 2 or a
     * streamed B operand).
     *
     * A K-step multiplies K_STEPS sub-steps of S streamed by H held fragments
     * (A streamed and B held, or the reverse when kStreamB). The streamed rows
     * are consumed as one sequence across the sub-steps: the LDS read of row
     * j + D is issued as soon as the WMMAs of row j are, and held fragment h
     * of sub-step ks + 1 right after the last WMMA that reads held fragment h
     * of sub-step ks. Every LDS read except the first D rows and the first
     * held set is then in flight behind Matrix Core work.
     *
     * ROCm 7.16 (LLVM a2529029) scheduled these loops that way on its own; the
     * LLVM 121a4fbc scheduler instead keeps one streamed fragment and waits
     * for each LDS read (lgkmcnt(0)) before its WMMAs, which costs the full
     * LDS latency once per streamed fragment and made the long-K WMMA tiles
     * 25-30% slower than with 7.16. The order is therefore written out, and
     * fragFence pins it: everything except LDS reads and WMMA may cross.
     *
     * D = 2 double-buffers the streamed operand (H + 2 live fragments). The
     * 4x4 warp tile keeps the whole next sub-step's streamed rows in flight
     * (D = S = 4): its 40 KB of LDS already limits it to 3 waves per SIMD,
     * where 256 VGPRs cost no occupancy, as with 7.16. The other tiles stay
     * within the occupancy their LDS allows with D = 2 in exchange for at
     * most one wave per SIMD on the 128-row WT2x2 tiles, which measured
     * faster than the unpipelined order. Single-sub-step tiles (BK = 16) keep
     * computeWMMA. */
    constexpr int kPipeS = kStreamB ? WT_N : WT_M;
    constexpr int kPipeH = kStreamB ? WT_M : WT_N;
    constexpr int kPipeD = (WT_M == 4 && WT_N == 4) ? 4 : 2;
    constexpr bool kPipeFrags = HIPDNN_WMMA_FRAG_ELEMS == 16 && kPipeS >= 2 &&
                                (K_STEPS >= 2 || kStreamB);
    auto fragFence = [&]() __attribute__((always_inline)) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
        // Everything but LDS reads and WMMA may cross.
        __builtin_amdgcn_sched_barrier(0x0676);
#endif
    };
    /* dqWord(w): pinned dequant of B word w (kPinnedDequant only). */
    auto computePiped = [&](auto buf, auto&& dqWord) __attribute__((always_inline))
    {
        const int k_off = hipdnn_wmma_k_off(sub);
        constexpr int R = K_STEPS * kPipeS;  // streamed rows per K-step
        half16 hf[K_STEPS][kPipeH];
        half16 sf[R];
        auto ldFrag = [&](half16& f, bool is_a, int blk, int ks)
            __attribute__((always_inline)) {
            const int off    = blk * WMMA_TILE + lane;
            u32x4* dst       = reinterpret_cast<u32x4*>(&f);
            const u32x4* src = reinterpret_cast<const u32x4*>(
                is_a ? stageA(buf, off, ks * WMMA_TILE + k_off)
                     : stageB(buf, off, ks * WMMA_TILE + k_off));
#pragma unroll
            for (int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 8; i++) dst[i] = src[i];
        };
        const int h_base = kStreamB ? wrow * WT_M : wcol * WT_N;
        const int s_base = kStreamB ? wcol * WT_N : wrow * WT_M;
        auto ldHeld = [&](int ks, int h) __attribute__((always_inline)) {
            ldFrag(hf[ks][h], kStreamB, h_base + h, ks);
        };
        auto ldStrm = [&](int j) __attribute__((always_inline)) {
            ldFrag(sf[j], !kStreamB, s_base + j % kPipeS, j / kPipeS);
        };
#pragma unroll
        for (int h = 0; h < kPipeH; h++) ldHeld(0, h);
#pragma unroll
        for (int j = 0; j < kPipeD; j++) ldStrm(j);
        fragFence();
#pragma unroll
        for (int j = 0; j < R; j++) {
            const int ks = j / kPipeS;
            const int s  = j % kPipeS;
            if constexpr (kPinnedDequant) {
              if (j >= R - B_U32) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                __builtin_amdgcn_sched_barrier(0);
#endif
                dqWord(j - (R - B_U32));
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                __builtin_amdgcn_sched_barrier(0);
#endif
              }
            }
#pragma unroll
            for (int h = 0; h < kPipeH; h++) {
                if constexpr (kStreamB)
                    acc[h][s] = HIPDNN_WMMA_F32_16X16X16_F16(
                        hf[ks][h], sf[j], acc[h][s]);
                else
                    acc[s][h] = HIPDNN_WMMA_F32_16X16X16_F16(
                        sf[j], hf[ks][h], acc[s][h]);
                if (s == kPipeS - 1 && ks + 1 < K_STEPS) {
                    fragFence();
                    ldHeld(ks + 1 < K_STEPS ? ks + 1 : ks, h);
                    fragFence();
                }
            }
            if constexpr (kMidStepWait && kFencedLoop) {
#if defined(__HIP_DEVICE_COMPILE__)
                if (j == kPipeS - 1) asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
            }
            if (j + kPipeD < R) {
                fragFence();
                ldStrm(j + kPipeD < R ? j + kPipeD : j);
                fragFence();
            }
        }
    };

    /* storeToShared split in two for the single-sub-step fenced loop: the
     * dequant of the prefetched B words into registers, and the LDS stores. */
    auto dequantRegs = [&](u32x4 (&dq)[B_U32]) __attribute__((always_inline))
    {
        if (b_valid) {
            if constexpr (kFencedLoop && !kPackInBranch) packGroup();
            const half2v bias2 = __builtin_bit_cast(half2v, bias_pk);
            const half2v scale2 = __builtin_bit_cast(half2v, s_pk);
#pragma unroll
            for (int w = 0; w < B_U32; w++) {
                const uint32_t packed = pf_b4[w];
                const uint32_t lo = packed & 0x0F0F0F0Fu;
                const uint32_t hi = (packed >> 4) & 0x0F0F0F0Fu;
                u32x4 raw;
                raw[0] = __builtin_amdgcn_perm(hi, lo, 0x0C040C00u);
                raw[1] = __builtin_amdgcn_perm(hi, lo, 0x0C050C01u);
                raw[2] = __builtin_amdgcn_perm(hi, lo, 0x0C060C02u);
                raw[3] = __builtin_amdgcn_perm(hi, lo, 0x0C070C03u);
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const half2v q =
                        __builtin_bit_cast(half2v, raw[i] | kMagicPk);
                    dq[w][i] = __builtin_bit_cast(uint32_t, (q + bias2) * scale2);
                }
            }
        } else {
#pragma unroll
            for (int w = 0; w < B_U32; w++) dq[w] = u32x4{0, 0, 0, 0};
        }
    };
    /* One B word of dequantRegs (pinned dequant; group constants already packed). */
    auto dequantWord = [&](u32x4 (&dq)[B_U32], int w) __attribute__((always_inline))
    {
        const half2v bias2 = __builtin_bit_cast(half2v, bias_pk);
        const half2v scale2 = __builtin_bit_cast(half2v, s_pk);
        const uint32_t packed = pf_b4[w];
        const uint32_t lo = packed & 0x0F0F0F0Fu;
        const uint32_t hi = (packed >> 4) & 0x0F0F0F0Fu;
        u32x4 raw;
        raw[0] = __builtin_amdgcn_perm(hi, lo, 0x0C040C00u);
        raw[1] = __builtin_amdgcn_perm(hi, lo, 0x0C050C01u);
        raw[2] = __builtin_amdgcn_perm(hi, lo, 0x0C060C02u);
        raw[3] = __builtin_amdgcn_perm(hi, lo, 0x0C070C03u);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const half2v q = __builtin_bit_cast(half2v, raw[i] | kMagicPk);
            dq[w][i] = __builtin_bit_cast(uint32_t, (q + bias2) * scale2);
        }
    };
    /* Unpipelined K-step with the dequant pinned between the last A row's WMMA
     * (kPinnedUnpiped). */
    auto computeWMMAPinned = [&](auto buf, u32x4 (&dq)[B_U32]) __attribute__((always_inline))
    {
        if constexpr (K_STEPS > 1) computeWMMA(buf, 0, K_STEPS - 1);
        constexpr int ks = K_STEPS - 1;
        const int k_off = hipdnn_wmma_k_off(sub);
        half16 b_frag[WT_N];
#pragma unroll
        for(int wn = 0; wn < WT_N; wn++) {
            int noff = (wcol * WT_N + wn) * WMMA_TILE;
            u32x4* dst = reinterpret_cast<u32x4*>(&b_frag[wn]);
            const u32x4* src = reinterpret_cast<const u32x4*>(stageB(buf, noff + lane, ks * WMMA_TILE + k_off));
#pragma unroll
            for(int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 8; i++) dst[i] = src[i];
        }
#pragma unroll
        for(int wm = 0; wm < WT_M; wm++) {
            int moff = (wrow * WT_M + wm) * WMMA_TILE;
            half16 a_frag;
            u32x4* dst = reinterpret_cast<u32x4*>(&a_frag);
            const u32x4* src = reinterpret_cast<const u32x4*>(stageA(buf, moff + lane, ks * WMMA_TILE + k_off));
#pragma unroll
            for(int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 8; i++) dst[i] = src[i];
            if (wm == WT_M - 1) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                __builtin_amdgcn_sched_barrier(0);
#endif
                if constexpr (!kPackInBranch) packGroup();
                dequantWord(dq, 0);
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
#pragma unroll
            for(int wn = 0; wn < WT_N; wn++) {
                acc[wm][wn] = HIPDNN_WMMA_F32_16X16X16_F16(a_frag, b_frag[wn], acc[wm][wn]);
                if (wm == WT_M - 1 && wn == WT_N / 2 - 1) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                    __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
                    for (int w = 1; w < B_U32; w++) dequantWord(dq, w);
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
            }
        }
    };
    auto storeRegs = [&](auto buf, const u32x4 (&dq)[B_U32]) __attribute__((always_inline))
    {
#pragma unroll
        for (int w = 0; w < B_U32; w++)
            reinterpret_cast<u32x4*>(stageB(buf, b_col, b_k8))[w] = dq[w];
#pragma unroll
        for(int c = 0; c < A_NCH; c++)
        {
            _Float16* dst = stageA(buf, a_row[c], a_koff[c]);
            if constexpr (A_CH == 8)
                *reinterpret_cast<u32x4*>(dst) = *reinterpret_cast<const u32x4*>(pf_a[c]);
            else
                *reinterpret_cast<u32x2*>(dst) = *reinterpret_cast<const u32x2*>(pf_a[c]);
        }
    };

    /* Single-sub-step (BK = 16) zero-point full tiles: read all WT_M + WT_N
     * fragments of the K-step before the first WMMA, as ROCm 7.16 (LLVM
     * a2529029) scheduled them. LLVM 121a4fbc reuses one A fragment register
     * set, so it waits for each A read (lgkmcnt(0)) before that row's WMMAs
     * and the read of the next row waits for them in turn. fragFence keeps
     * the reads above the WMMAs (the waits become partial); mid() runs
     * between the reads and the WMMAs. */
    auto computeAllFrags = [&](auto buf, auto&& mid) __attribute__((always_inline))
    {
#pragma unroll
        for(int ks = 0; ks < K_STEPS; ks++)
        {
            const int k_off = hipdnn_wmma_k_off(sub);
            half16 b_frag[WT_N];
            half16 a_frag[WT_M];
#pragma unroll
            for(int wn = 0; wn < WT_N; wn++)
            {
                int noff         = (wcol * WT_N + wn) * WMMA_TILE;
                u32x4* dst       = reinterpret_cast<u32x4*>(&b_frag[wn]);
                const u32x4* src = reinterpret_cast<const u32x4*>(
                    stageB(buf, noff + lane, ks * WMMA_TILE + k_off));
#pragma unroll
                for(int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 8; i++)
                    dst[i] = src[i];
            }
#pragma unroll
            for(int wm = 0; wm < WT_M; wm++)
            {
                int moff         = (wrow * WT_M + wm) * WMMA_TILE;
                u32x4* dst       = reinterpret_cast<u32x4*>(&a_frag[wm]);
                const u32x4* src = reinterpret_cast<const u32x4*>(
                    stageA(buf, moff + lane, ks * WMMA_TILE + k_off));
#pragma unroll
                for(int i = 0; i < HIPDNN_WMMA_FRAG_ELEMS / 8; i++)
                    dst[i] = src[i];
            }
            fragFence();
            if (ks == 0) mid();
#pragma unroll
            for(int wm = 0; wm < WT_M; wm++)
#pragma unroll
                for(int wn = 0; wn < WT_N; wn++)
                    acc[wm][wn] = HIPDNN_WMMA_F32_16X16X16_F16(
                        a_frag[wm], b_frag[wn], acc[wm][wn]);
        }
    };

    /* Bounds-checked tiles skip the Matrix Core work of a warp whose rows all
     * lie beyond M: those accumulators are never stored. Only the fenced,
     * pipelined (K_STEPS >= 2) dense fused class does this; the grouped,
     * plain-FP16 and other callers keep their code. The test is wave-uniform
     * and every warp still stages its share of the tile and joins each
     * barrier. Without it a 64-row query on a 128-row tile ran as long as a
     * full tile with LLVM 121a4fbc, where ROCm 7.16 needed about 60% of that
     * time. The single-sub-step (BK = 16) tiles keep every warp's WMMA: there
     * the skip made a 32-row query on the 64x64 tile 20% slower. */
    [[maybe_unused]] const bool warp_rows_live =
        !(kFencedLoop && BOUNDS_CHECK && kPipeFrags) ||
        ((wrow * WT_M * WMMA_TILE) < M - row0);
    // issueLoads takes this thread's absolute k, which is what the quant-group
    // tracking keys on; the source pointers advance themselves.
    issueLoads(b_k8);
    storeToShared(0);
    HIPDNN_LDS_BARRIER();

    /* The store stays after the whole WMMA sequence.
     *
     * Splitting the sequence and dequantizing the next tile in the middle looks
     * like it should hide the dequant behind Matrix Core work, and it was tried:
     * it costs 3-38% depending on the tile, because the WT_N fragments have to
     * stay live across the store and the extra pressure spills into worse
     * scheduling. The compiler already interleaves the tail of the WMMA sequence
     * with the dequant on its own. */
    /* Dense fused tiles pin the K-step's software pipeline instead of
     * leaving its shape to the scheduler, whose choices here differ between
     * compiler releases enough to serialize the prefetch:
     *
     * - The stages swap as pointers rather than being indexed by a 0/1 buffer
     *   number. smA[buf] is base + buf * stride, which the compiler may select
     *   as a 64-bit multiply-add whose undefined high addend half is an
     *   arbitrary register; when that register is the destination of the
     *   K-step's own global prefetch, the false read makes the K-step wait for
     *   the prefetch before its first LDS read.
     * - prefetchFence keeps the global reads ahead of the WMMA they are meant
     *   to overlap. Register-pressure rescheduling may otherwise sink each read
     *   next to its LDS store and wait for it there.
     * - dequantFence keeps the dequant behind every LDS read of the K-step.
     *   The dequant is the first consumer of the prefetch; hoisted above the
     *   reads it waits for global memory before any Matrix Core work is in
     *   flight. It may still overlap the WMMA of the last K sub-step.
     *
     * The fences are scheduling-only (no device synchronization). Each mask
     * lists the instruction classes allowed to cross, and a fence orders only
     * the classes it blocks, so each blocks both sides it separates.
     *
     * Only full-tile (!BOUNDS_CHECK) instantiations take this loop; they are
     * the ones whose schedule regressed. Bounds-checked tiles kept their
     * schedule quality across compiler releases and keep the plain loop, as
     * do the ragged, K-tail and runtime-optional variants, single-row
     * (WT_M == 1) warp tiles and the gfx12-style encoding, none of which were
     * re-qualified with this schedule. Single-column (WT_N == 1, BN = 32)
     * warp tiles also keep the plain loop: their code did not regress with
     * LLVM 121a4fbc, and the fenced loop made the M = 16384, N = 32 table
     * entries 8% slower than both compilers' plain loop. */
    if constexpr (kFencedLoop) {
        auto prefetchFence = [&]() __attribute__((always_inline)) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
            // Everything but global/buffer reads and WMMA may cross.
            __builtin_amdgcn_sched_barrier(0x07C6);
#endif
        };
        auto stepFence = [&]() __attribute__((always_inline)) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
            // Only SALU and global/buffer accesses may cross.
            __builtin_amdgcn_sched_barrier(0x0074);
#endif
        };
        auto dequantFence = [&]() __attribute__((always_inline)) {
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
            // Only SALU, WMMA and global/buffer accesses may cross.
            __builtin_amdgcn_sched_barrier(0x007C);
#endif
        };
      if constexpr (kPipeFrags) {
        // Pipelined tiles name the stages by byte offset: as row pointers the
        // compiler rebuilt every per-lane LDS address on each K-step (about
        // ten extra VALU on the 128x256 WT2x4 tile, whose 128-VGPR budget
        // leaves no room to keep them).
        StageOff rd{0u, 0u};
        StageOff wr{unsigned(sizeof(smA[0])), unsigned(sizeof(smB[0]))};
        for(int t = BK_T; t < K; t += BK_T)
        {
            issueLoads(t + b_k8);
            prefetchFence();
            if constexpr (kPinnedUnpiped) {
                u32x4 dq[B_U32];
                computeWMMAPinned(rd, dq);
                dequantFence();
                storeRegs(wr, dq);
            } else if constexpr (kPinnedDequant) {
                u32x4 dq[B_U32];
                auto dqw = [&](int w) __attribute__((always_inline)) { dequantWord(dq, w); };
                if (warp_rows_live) computePiped(rd, dqw);
                else { for (int w = 0; w < B_U32; w++) dequantWord(dq, w); }
                dequantFence();
                storeRegs(wr, dq);
            } else {
                if (warp_rows_live) computePiped(rd, [](int) {});
                dequantFence();
                storeToShared(wr);
            }
            HIPDNN_LDS_BARRIER();
            const StageOff read = rd;
            rd = wr;
            wr = read;
        }
        if (warp_rows_live) computeWMMA(rd, 0, K_STEPS);
      } else {
        StagePtrs rd{smA[0], smB[0]};
        StagePtrs wr{smA[1], smB[1]};
        for(int t = BK_T; t < K; t += BK_T)
        {
            issueLoads(t + b_k8);
            prefetchFence();
            if constexpr (!BOUNDS_CHECK && USE_ZEROS) {
                /* ROCm 7.16 order: fragment reads, then the dequant of the
                 * prefetched B (its global wait behind the LDS reads), then
                 * the WMMA, which no longer waits for the dequant VALU.
                 * Zero-point full tiles only: the bounds-checked and the
                 * symmetric (no zero point) instances measured slower with
                 * it (7.16 also kept the bounds-checked dequant after the
                 * WMMA). */
                u32x4 dq[B_U32];
                auto mid = [&]() __attribute__((always_inline)) {
                    stepFence();
                    dequantRegs(dq);
                    stepFence();
                };
                computeAllFrags(rd, mid);
                dequantFence();
                storeRegs(wr, dq);
            } else {
                if (warp_rows_live) computeWMMA(rd, 0, K_STEPS);
                if constexpr (kSingleStep22) stepFence();
                else dequantFence();
                storeToShared(wr);
            }
            HIPDNN_LDS_BARRIER();
            const StagePtrs read = rd;
            rd = wr;
            wr = read;
        }
        if (warp_rows_live) computeWMMA(rd, 0, K_STEPS);
      }
    } else {
        /* Plain fp16 GEMM (separate-dequant B), full tiles with a 2x2 or larger
         * warp tile: keep the K-step's global prefetch above the WMMA it is
         * meant to overlap. LLVM 121a4fbc sinks the global loads below most of
         * the step's WMMA (on the 128x256 tile into registers reused from the
         * A fragments), so the LDS store right after them waits for the full
         * global latency every K-step; ROCm 7.16 issued them at the top of the
         * step. Same mask as prefetchFence above: everything but global/buffer
         * reads and WMMA may cross, so only the loads are pinned.
         * Scheduling-only. The 128x256 instance is child task
         * cfg59_nativepath_fix_1206's verified fx1 repair; this generalizes it
         * to the other plain full-tile instances with the same sunk-prefetch
         * ISA (64x64, 64x128, 128x64, 128x128 WT2x2, 256x128 WT4x2). */
        constexpr bool kPlainPrefetchFence =
            !HIPDNN_WMMA_GFX12 && !FUSED_DQ && !BOUNDS_CHECK &&
            !EXPLICIT_TILE && !CHECK_K_TAIL && !RUNTIME_OPTIONAL &&
            WT_M >= 2 && WT_N >= 2;
        int buf = 0;
        for(int t = BK_T; t < K; t += BK_T)
        {
            int nxt = 1 - buf;
            issueLoads(t + b_k8);
#if defined(__HIP_DEVICE_COMPILE__) && __has_builtin(__builtin_amdgcn_sched_barrier)
            if constexpr (kPlainPrefetchFence)
                __builtin_amdgcn_sched_barrier(0x07C6);
#endif
            if constexpr (kPlainPrefetchFence && K_STEPS >= 2) {
                computeSplitLast(buf, [&]() __attribute__((always_inline)) { storeToShared(nxt); });
            } else {
                if (warp_rows_live) computeWMMA(buf, 0, K_STEPS);
                storeToShared(nxt);
            }
            HIPDNN_LDS_BARRIER();
            buf = nxt;
        }
        if (warp_rows_live) computeWMMA(buf, 0, K_STEPS);
    }

#pragma unroll
    for(int wm = 0; wm < WT_M; wm++)
    {
        int mbase = row0 + (wrow * WT_M + wm) * WMMA_TILE;
#pragma unroll
        for(int wn = 0; wn < WT_N; wn++)
        {
            int nbase = col0 + (wcol * WT_N + wn) * WMMA_TILE;
            // One row pointer per 16x16 tile, then a compile-time row offset
            // (r - r0 folds to e*2, or e on gfx12) times ldc per element.
            // Written as C[(mbase + r) * ldc + ...], ROCm 7.16 recomputes the
            // whole 32-bit index, sign-extends it and does a 64-bit shift and
            // add for every stored element: +160 VALU per tile in the 256x128
            // WT4x2 epilogue, which 7.14 had folded into one pointer.
            const int r0 = hipdnn_wmma_acc_row(sub, 0);
            _Float16* crow = C + static_cast<int64_t>(mbase + r0) * ldc + nbase + lane;
#pragma unroll
            for(int e = 0; e < 8; e++)
            {
                int r = hipdnn_wmma_acc_row(sub, e);
                _Float16* cp = crow + static_cast<int64_t>(r - r0) * ldc;
                const int tile_r =
                    (wrow * WT_M + wm) * WMMA_TILE + r;
                if constexpr (BOUNDS_CHECK) {
                    if (mbase + r < M && nbase + lane < N &&
                        (!EXPLICIT_TILE || tile_r < tile_rows)) {
                        float value = acc[wm][wn][e];
                        if constexpr (ADD_BIAS) {
                            if constexpr (RUNTIME_OPTIONAL) {
                                if (output_bias)
                                    value += static_cast<float>(output_bias[nbase + lane]);
                            } else {
                                value += static_cast<float>(output_bias[nbase + lane]);
                            }
                        }
                        *cp = (_Float16)value;
                    }
                } else {
                    float value = acc[wm][wn][e];
                    if constexpr (ADD_BIAS) {
                        if constexpr (RUNTIME_OPTIONAL) {
                            if (output_bias)
                                value += static_cast<float>(output_bias[nbase + lane]);
                        } else {
                            value += static_cast<float>(output_bias[nbase + lane]);
                        }
                    }
                    *cp = (_Float16)value;
                }
            }
        }
    }
}


#endif // HIPDNN_MATMUL_NBITS_WMMA_CORE_H
