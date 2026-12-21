/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The GGML Q4_0 block layout follows ggml-common.h in llama.cpp. llama.cpp is
// Copyright (c) 2023-2026 The ggml authors and is distributed under the MIT
// License; see lib/Runtime/Kernels/licenses/llama.cpp/LICENSE.

/* MatMulNBits weight preparation from foreign block-quantized formats; the
 * contract is in hip_custom_kernels.h (hip_matmul_nbits_prepack).
 *
 * GGML Q4_0 -> bits=4, block_size=32 MatMulNBits.
 *
 * Both layouts store K/32 blocks per row with rows dense, so source block g
 * (row g / (K/32)) lands at B[16 g, 16 g + 16) and scales[g] for every g:
 * the conversion is a flat map over the N * K/32 blocks and never needs the
 * row index. Per block it reads exactly the 18 source bytes, writes 16 bytes
 * of B and the 2 bytes of d unchanged, and moves nibbles only -- no value is
 * decoded, so it is exact by construction.
 *
 * Memory access. A block is 18 bytes, so with a 2-byte aligned source the
 * blocks alternate between starting at 0 and 2 mod 4, but a pair of adjacent
 * blocks is 36 bytes, a whole number of dwords. The kernel therefore converts
 * pairs, phased so that every pair starts on a dword boundary: from block 0
 * when the source starts at 0 mod 4, from block 1 (block 0 converted alone)
 * when it starts at 2 mod 4. That case is a property of the source base, the
 * same for every lane, so the pair code has no per-lane alignment selector.
 * A pair {d0, qs0[16], d1, qs1[16]} is nine dwords, read as 16 bytes at +0,
 * 16 at +16 and 4 at +32: exactly its 36 bytes, no neighbour's byte and
 * nothing past the source. The second block's qs are then four whole dwords;
 * only the first block's need a 2-byte realignment. Both scales sit in the
 * first and fifth dwords and leave as one 4-byte store when the pair's scale
 * slot is dword aligned, which again holds for every pair or for none
 * (otherwise as two 2-byte stores, kept separate by making them relaxed
 * atomics). The B half of a pair is 32 contiguous bytes, two 16-byte stores.
 *
 * Coalescing. Consecutive lanes take consecutive pairs, so each load and
 * store instruction has a 36-byte (source) or 32-byte (B) lane stride and the
 * three loads, or two B stores, of one round together cover the wave's
 * contiguous span exactly once; no single instruction is gap free. The 4-byte
 * scale store writes one gap-free span per wave. No LDS staging, no barrier.
 *
 * Edge blocks. Outside the pairs there are at most two blocks: block 0 when
 * the source starts at 2 mod 4, and the last block when an odd count remains
 * after the pairs. Their alignment is fixed (block 0 starts at 2 mod 4, the
 * last lone block at 0 mod 4), and the last workgroup converts them with two
 * single threads, using volatile reads so that these uniform-address reads
 * stay vector-memory loads (see convert_lone_block).
 *
 * Work split. A workgroup owns a tile of kPairsPerWorkgroup consecutive
 * pairs; each thread handles kPairsPerThread of them, kThreads apart, so
 * every round keeps the wave-contiguous pattern above. Tile bases are
 * workgroup-uniform and in-tile offsets fit 32 bits. Every workgroup but
 * possibly the last owns a full tile and runs without per-pair bounds checks;
 * only a partial last tile checks each pair. A thread issues all of its loads
 * before its first store. The kernel is meant to be memory-bound (18 bytes
 * read and 18 written per 32 weights against roughly fifteen VALU operations
 * per block); that is a design estimate, not a measurement. */

#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>

#include "matmul_nbits_ggml_formats.h"

#include <cstddef>
#include <cstdint>

namespace {

constexpr int kQ4_0BlockElems = 32;
constexpr int kQ4_0BlockBytes = 18;
constexpr int kU4BlobBytes = kQ4_0BlockElems / 2;
constexpr int kScaleBytes = 2;

constexpr uint32_t kPairSrcBytes = 2 * kQ4_0BlockBytes;
constexpr uint32_t kPairBBytes = 2 * kU4BlobBytes;
static_assert(kPairSrcBytes % 4 == 0,
              "pairs of a dword-aligned first pair must all be dword aligned");

constexpr int kThreads = 256;
constexpr int kPairsPerThread = 2;
constexpr int kPairsPerWorkgroup = kThreads * kPairsPerThread;
static_assert(uint64_t{kPairsPerWorkgroup} * kPairSrcBytes <= UINT32_MAX,
              "in-tile byte offsets must fit 32 bits");

typedef uint32_t U32x4 __attribute__((ext_vector_type(4)));
// Global multi-dword accesses need dword alignment only; this type tells the
// compiler so, letting a 16-byte access at a 4-byte aligned address remain a
// single dwordx4 instruction.
typedef U32x4 U32x4Dword __attribute__((aligned(4)));

// v_perm_b32 selectors; byte k of the selector picks byte k of the result
// from {hi, lo}, with lo as bytes 0..3 and hi as bytes 4..7.
constexpr uint32_t kSelShift2 = 0x05040302u;    // ({hi, lo} >> 16)
constexpr uint32_t kSelEvenBytes = 0x06040200u; // lo.b0 lo.b2 hi.b0 hi.b2
constexpr uint32_t kSelOddBytes = 0x07050301u;  // lo.b1 lo.b3 hi.b1 hi.b3

constexpr uint32_t kLowNibbles = 0x0F0F0F0Fu;
constexpr uint32_t kHighNibbles = 0xF0F0F0F0u;

// The dword starting 2 bytes into `lo`: the realignment of qs that follow a
// dword-aligned d.
__device__ __forceinline__ uint32_t shift2(uint32_t hi, uint32_t lo) {
  return __builtin_amdgcn_perm(hi, lo, kSelShift2);
}

/* Repacks the 16 qs bytes of one Q4_0 block, as dwords q0..q3 in memory
 * order, into its 16 bytes of B. Weight j is the low nibble of qs[j], weight
 * j + 16 its high nibble. MatMulNBits byte i holds weights 2i (low) and 2i + 1
 * (high): output byte i < 8 pairs the low nibbles of qs[2i] and qs[2i+1],
 * byte 8 + i their high nibbles. Gathering the even and odd qs bytes makes
 * both a mask and shift. */
__device__ __forceinline__ U32x4 qs_to_u4(uint32_t q0, uint32_t q1,
                                          uint32_t q2, uint32_t q3) {
  const uint32_t e01 = __builtin_amdgcn_perm(q1, q0, kSelEvenBytes);
  const uint32_t o01 = __builtin_amdgcn_perm(q1, q0, kSelOddBytes);
  const uint32_t e23 = __builtin_amdgcn_perm(q3, q2, kSelEvenBytes);
  const uint32_t o23 = __builtin_amdgcn_perm(q3, q2, kSelOddBytes);
  U32x4 out;
  out.x = (e01 & kLowNibbles) | ((o01 & kLowNibbles) << 4);
  out.y = (e23 & kLowNibbles) | ((o23 & kLowNibbles) << 4);
  out.z = ((e01 >> 4) & kLowNibbles) | (o01 & kHighNibbles);
  out.w = ((e23 >> 4) & kLowNibbles) | (o23 & kHighNibbles);
  return out;
}

/* The nine dwords of a dword-aligned pair: lo = {d0 | qs0[0..1], qs0[2..13]},
 * mid = {qs0[14..15] | d1, qs1[0..11]}, last = qs1[12..15]. */
struct Q4_0Pair {
  U32x4 lo;
  U32x4 mid;
  uint32_t last;
};

// Writes the pair's 32 bytes of B and returns its scales, d0 in the low half.
__device__ __forceinline__ uint32_t convert_pair(const Q4_0Pair& p,
                                                 U32x4* b0, U32x4* b1) {
  *b0 = qs_to_u4(shift2(p.lo.y, p.lo.x), shift2(p.lo.z, p.lo.y),
                 shift2(p.lo.w, p.lo.z), shift2(p.mid.x, p.lo.w));
  *b1 = qs_to_u4(p.mid.y, p.mid.z, p.mid.w, p.last);
  return (p.lo.x & 0xFFFFu) | (p.mid.x & 0xFFFF0000u);
}

/* Converts the pairs of one workgroup tile. `src`, `b` and `scales` point at
 * the tile's first block and are workgroup-uniform; `src` is dword aligned,
 * and `scales` is when kScalePairAligned. Every in-tile byte offset fits 32
 * bits. kFullTile means all kPairsPerWorkgroup pairs exist; otherwise only
 * the first `valid` do, and missing pairs are neither read nor written. */
template <bool kFullTile, bool kScalePairAligned>
__device__ __forceinline__ void convert_q4_0_pair_tile(
    const unsigned char* __restrict__ src, unsigned char* __restrict__ b,
    uint16_t* __restrict__ scales, uint32_t lane, uint32_t valid) {
  Q4_0Pair pair[kPairsPerThread];
#pragma unroll
  for (int r = 0; r < kPairsPerThread; ++r) {
    const uint32_t idx = lane + r * kThreads;
    if (kFullTile || idx < valid) {
      const unsigned char* p = src + idx * kPairSrcBytes;
      pair[r].lo = *reinterpret_cast<const U32x4Dword*>(p);
      pair[r].mid = *reinterpret_cast<const U32x4Dword*>(p + 16);
      pair[r].last = *reinterpret_cast<const uint32_t*>(p + 32);
    }
  }
#pragma unroll
  for (int r = 0; r < kPairsPerThread; ++r) {
    const uint32_t idx = lane + r * kThreads;
    if (kFullTile || idx < valid) {
      U32x4 b0, b1;
      const uint32_t d01 = convert_pair(pair[r], &b0, &b1);
      unsigned char* q = b + idx * kPairBBytes;
      *reinterpret_cast<U32x4Dword*>(q) = b0;
      *reinterpret_cast<U32x4Dword*>(q + kU4BlobBytes) = b1;
      if (kScalePairAligned) {
        reinterpret_cast<uint32_t*>(scales)[idx] = d01;
      } else {
        // The pair's slot is only 2-byte aligned. Plain stores here get
        // merged into one misaligned 4-byte store; relaxed atomic stores
        // are never merged and, unlike volatile ones, add no wait.
        __hip_atomic_store(scales + 2 * idx, static_cast<uint16_t>(d01),
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(scales + 2 * idx + 1,
                           static_cast<uint16_t>(d01 >> 16), __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
      }
    }
  }
}

/* Converts one block outside the pairs. kStartsOddHalf: the block starts at
 * 2 mod 4, so d is a 2-byte read and qs a dword-aligned 16-byte one;
 * otherwise d and qs[0..13] are one 16-byte read and qs[14..15] a 2-byte one.
 * Either way exactly the block's 18 bytes are read.
 *
 * The reads are volatile so that they stay vector-memory loads. Their address
 * is uniform, so plain reads may become scalar loads, and a scalar load
 * addresses in dwords: folded as {src, +2} with src at 2 mod 4 (the head
 * block), or at a 16-byte read that is only dword aligned, it need not fetch
 * the bytes asked for. Volatile reads are never scalarized and keep their
 * exact width; the extra cost is a few loads of at most two threads. */
template <bool kStartsOddHalf>
__device__ __forceinline__ void convert_lone_block(
    const unsigned char* __restrict__ src, unsigned char* __restrict__ b,
    uint16_t* __restrict__ scale) {
  typedef const volatile U32x4Dword VolatileU32x4;
  typedef const volatile uint16_t VolatileU16;
  U32x4 packed;
  uint16_t d;
  if (kStartsOddHalf) {
    d = *reinterpret_cast<VolatileU16*>(src);
    const U32x4 qs = *reinterpret_cast<VolatileU32x4*>(src + kScaleBytes);
    packed = qs_to_u4(qs.x, qs.y, qs.z, qs.w);
  } else {
    const U32x4 raw = *reinterpret_cast<VolatileU32x4*>(src);
    const uint32_t tail = *reinterpret_cast<VolatileU16*>(
        src + kQ4_0BlockBytes - kScaleBytes);
    d = static_cast<uint16_t>(raw.x);
    packed = qs_to_u4(shift2(raw.y, raw.x), shift2(raw.z, raw.y),
                      shift2(raw.w, raw.z), shift2(tail, raw.w));
  }
  *reinterpret_cast<U32x4Dword*>(b) = packed;
  *scale = d;
}

// Whether the source starts at 2 mod 4, i.e. block 0 is converted alone and
// the pairs start at block 1. The launcher and the kernel both derive it from
// the same address.
__host__ __device__ __forceinline__ uint64_t lone_head_blocks(const void* src) {
  return (reinterpret_cast<uintptr_t>(src) & 2u) ? 1u : 0u;
}

/* num_blocks >= 1. The launcher sizes the grid as
 * max(1, ceil(pairs / kPairsPerWorkgroup)), so the first pair of every
 * workgroup is at most `pairs` and exactly the last one has
 * `remaining <= kPairsPerWorkgroup`; it alone may take the bounds-checked
 * path, and it converts the lone blocks. All branches but the lone-block
 * thread choice are workgroup-uniform. kScalePairAligned: the scale slot of
 * the first pair (hence of every pair) is dword aligned. */
template <bool kScalePairAligned>
__global__ __launch_bounds__(kThreads) void ggml_q4_0_to_matmul_nbits_u4_kernel(
    const unsigned char* __restrict__ src, unsigned char* __restrict__ b,
    uint16_t* __restrict__ scales, uint64_t num_blocks) {
  const uint64_t head = lone_head_blocks(src);
  const uint64_t pairs = (num_blocks - head) / 2;
  const uint64_t first_pair =
      static_cast<uint64_t>(blockIdx.x) * kPairsPerWorkgroup;
  const uint64_t remaining = pairs - first_pair;
  if (remaining != 0) {
    const uint64_t first_block = head + 2 * first_pair;
    const unsigned char* tile_src = src + first_block * kQ4_0BlockBytes;
    unsigned char* tile_b = b + first_block * kU4BlobBytes;
    uint16_t* tile_scales = scales + first_block;
    if (remaining >= kPairsPerWorkgroup)
      convert_q4_0_pair_tile<true, kScalePairAligned>(
          tile_src, tile_b, tile_scales, threadIdx.x, kPairsPerWorkgroup);
    else
      convert_q4_0_pair_tile<false, kScalePairAligned>(
          tile_src, tile_b, tile_scales, threadIdx.x,
          static_cast<uint32_t>(remaining));
  }
  if (remaining <= kPairsPerWorkgroup) {
    // Different waves, so the two lone blocks convert concurrently.
    if (head != 0 && threadIdx.x == 0)
      convert_lone_block<true>(src, b, scales);
    // The trailing lone block starts at 0 mod 4: with a 0 mod 4 source it has
    // an even index, with a 2 mod 4 source an odd one.
    if (((num_blocks - head) & 1) != 0 && threadIdx.x == kThreads - 1) {
      const uint64_t last = num_blocks - 1;
      convert_lone_block<false>(src + last * kQ4_0BlockBytes,
                                b + last * kU4BlobBytes, scales + last);
    }
  }
}


/* ---------------------------------------------------------------------------
 * GGML Q8_0 -> bits = 8, block_size = 32.
 *
 * A Q8_0 block is {uint16 d; int8 qs[32]}, 34 bytes, so like Q4_0 the blocks
 * of a 2-byte aligned source alternate between 0 and 2 mod 4 while a pair is
 * 68 bytes, seventeen whole dwords. The same phasing applies: pairs start on a
 * dword (block 0 alone when the source starts at 2 mod 4), a pair is read as
 * four 16-byte loads and one 4-byte load -- exactly its 68 bytes -- and at most
 * one head and one tail block are converted alone. The first block's 32 codes
 * start 2 bytes into the pair and are realigned with v_perm; the second
 * block's are dwords 9..16 as they are. A code becomes q + 128 by flipping its
 * sign bit (one XOR per dword, every value -128..127 included), and d is copied
 * bit for bit, so the default bits=8 zero point 128 gives back d * q exactly.
 * The B half of a pair is 64 contiguous bytes, four 16-byte stores; the two
 * scales leave as one 4-byte store or two relaxed 2-byte atomic stores, as for
 * Q4_0. No LDS, no barrier; each thread issues all its loads before storing.
 * ------------------------------------------------------------------------- */

constexpr uint32_t kQ8BlobBytes = 32;
constexpr uint32_t kQ8PairSrcBytes = 2 * ggml_prep::kQ8_0BlockBytes;
constexpr uint32_t kQ8PairBBytes = 2 * kQ8BlobBytes;
static_assert(kQ8PairSrcBytes % 4 == 0,
              "pairs of a dword-aligned first pair must all be dword aligned");
constexpr int kQ8PairsPerThread = 2;
constexpr int kQ8PairsPerWorkgroup = kThreads * kQ8PairsPerThread;
static_assert(uint64_t{kQ8PairsPerWorkgroup} * kQ8PairSrcBytes <= UINT32_MAX,
              "in-tile byte offsets must fit 32 bits");

// Dwords 0..16 of a dword-aligned pair.
struct Q8_0Pair {
  U32x4 a, b, c, d;
  uint32_t e;
};

__device__ __forceinline__ void put4(uint32_t* w, const U32x4& v) {
  w[0] = v.x;
  w[1] = v.y;
  w[2] = v.z;
  w[3] = v.w;
}

__device__ __forceinline__ U32x4 get4(const uint32_t* w) {
  U32x4 v;
  v.x = w[0];
  v.y = w[1];
  v.z = w[2];
  v.w = w[3];
  return v;
}

// Writes the pair's 64 bytes of B (out[0..3]) and returns d0 | d1 << 16;
// the block code is ggml_prep::q8_0_pair_to_u8.
__device__ __forceinline__ uint32_t convert_q8_0_pair(const Q8_0Pair& p,
                                                      U32x4* out) {
  uint32_t w[17], o[16];
  put4(w, p.a);
  put4(w + 4, p.b);
  put4(w + 8, p.c);
  put4(w + 12, p.d);
  w[16] = p.e;
  const uint32_t d01 = ggml_prep::q8_0_pair_to_u8(w, o);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    out[i] = get4(o + 4 * i);
  return d01;
}

template <bool kFullTile, bool kScalePairAligned>
__device__ __forceinline__ void convert_q8_0_pair_tile(
    const unsigned char* __restrict__ src, unsigned char* __restrict__ b,
    uint16_t* __restrict__ scales, uint32_t lane, uint32_t valid) {
  Q8_0Pair pair[kQ8PairsPerThread];
#pragma unroll
  for (int r = 0; r < kQ8PairsPerThread; ++r) {
    const uint32_t idx = lane + r * kThreads;
    if (kFullTile || idx < valid) {
      const unsigned char* p = src + idx * kQ8PairSrcBytes;
      pair[r].a = *reinterpret_cast<const U32x4Dword*>(p);
      pair[r].b = *reinterpret_cast<const U32x4Dword*>(p + 16);
      pair[r].c = *reinterpret_cast<const U32x4Dword*>(p + 32);
      pair[r].d = *reinterpret_cast<const U32x4Dword*>(p + 48);
      pair[r].e = *reinterpret_cast<const uint32_t*>(p + 64);
    }
  }
#pragma unroll
  for (int r = 0; r < kQ8PairsPerThread; ++r) {
    const uint32_t idx = lane + r * kThreads;
    if (kFullTile || idx < valid) {
      U32x4 out[4];
      const uint32_t d01 = convert_q8_0_pair(pair[r], out);
      unsigned char* q = b + idx * kQ8PairBBytes;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        *reinterpret_cast<U32x4Dword*>(q + 16 * i) = out[i];
      if (kScalePairAligned) {
        reinterpret_cast<uint32_t*>(scales)[idx] = d01;
      } else {
        __hip_atomic_store(scales + 2 * idx, static_cast<uint16_t>(d01),
                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        __hip_atomic_store(scales + 2 * idx + 1,
                           static_cast<uint16_t>(d01 >> 16), __ATOMIC_RELAXED,
                           __HIP_MEMORY_SCOPE_AGENT);
      }
    }
  }
}

/* One Q8_0 block outside the pairs; exactly its 34 bytes are read, with
 * volatile vector loads for the reason convert_lone_block gives. */
template <bool kStartsOddHalf>
__device__ __forceinline__ void convert_q8_0_lone_block(
    const unsigned char* __restrict__ src, unsigned char* __restrict__ b,
    uint16_t* __restrict__ scale) {
  typedef const volatile U32x4Dword VolatileU32x4;
  typedef const volatile uint16_t VolatileU16;
  uint32_t w[8], o[8];
  uint16_t d;
  if (kStartsOddHalf) {
    d = *reinterpret_cast<VolatileU16*>(src);
    put4(w, U32x4(*reinterpret_cast<VolatileU32x4*>(src + kScaleBytes)));
    put4(w + 4,
         U32x4(*reinterpret_cast<VolatileU32x4*>(src + kScaleBytes + 16)));
    ggml_prep::q8_0_odd_block_to_u8(w, o);
  } else {
    put4(w, U32x4(*reinterpret_cast<VolatileU32x4*>(src)));
    put4(w + 4, U32x4(*reinterpret_cast<VolatileU32x4*>(src + 16)));
    const uint32_t tail = *reinterpret_cast<VolatileU16*>(
        src + ggml_prep::kQ8_0BlockBytes - kScaleBytes);
    d = ggml_prep::q8_0_even_block_to_u8(w, tail, o);
  }
  *reinterpret_cast<U32x4Dword*>(b) = get4(o);
  *reinterpret_cast<U32x4Dword*>(b + 16) = get4(o + 4);
  *scale = d;
}

// Grid and lone-block policy as ggml_q4_0_to_matmul_nbits_u4_kernel.
template <bool kScalePairAligned>
__global__ __launch_bounds__(kThreads) void ggml_q8_0_to_matmul_nbits_u8_kernel(
    const unsigned char* __restrict__ src, unsigned char* __restrict__ b,
    uint16_t* __restrict__ scales, uint64_t num_blocks) {
  const uint64_t head = lone_head_blocks(src);
  const uint64_t pairs = (num_blocks - head) / 2;
  const uint64_t first_pair =
      static_cast<uint64_t>(blockIdx.x) * kQ8PairsPerWorkgroup;
  const uint64_t remaining = pairs - first_pair;
  if (remaining != 0) {
    const uint64_t first_block = head + 2 * first_pair;
    const unsigned char* tile_src =
        src + first_block * ggml_prep::kQ8_0BlockBytes;
    unsigned char* tile_b = b + first_block * kQ8BlobBytes;
    uint16_t* tile_scales = scales + first_block;
    if (remaining >= kQ8PairsPerWorkgroup)
      convert_q8_0_pair_tile<true, kScalePairAligned>(
          tile_src, tile_b, tile_scales, threadIdx.x, kQ8PairsPerWorkgroup);
    else
      convert_q8_0_pair_tile<false, kScalePairAligned>(
          tile_src, tile_b, tile_scales, threadIdx.x,
          static_cast<uint32_t>(remaining));
  }
  if (remaining <= kQ8PairsPerWorkgroup) {
    if (head != 0 && threadIdx.x == 0)
      convert_q8_0_lone_block<true>(src, b, scales);
    if (((num_blocks - head) & 1) != 0 && threadIdx.x == kThreads - 1) {
      const uint64_t last = num_blocks - 1;
      convert_q8_0_lone_block<false>(
          src + last * ggml_prep::kQ8_0BlockBytes, b + last * kQ8BlobBytes,
          scales + last);
    }
  }
}

/* ---------------------------------------------------------------------------
 * GGML Q4_K -> bits = 4, block_size = 32, plus the affine records.
 *
 * A 144-byte superblock is nine 16-byte chunks: chunk 0 is the header
 * {d, dmin, scales[12]}, chunks 1..8 are qs[16(p-1) .. 16p). With a 4-byte
 * aligned source every chunk is a dword-aligned 16-byte load, so each lane
 * converts one chunk at a time and a wave reads 512 contiguous bytes per load
 * instruction, exactly the source bytes, no overread. Per superblock sb:
 *   header chunk -> affine[sb] (the 16 header bytes, unchanged) and
 *                   scales[8 sb .. 8 sb + 8) = FP16 RN(d * sc_g), one 16-byte
 *                   store each;
 *   qs chunk h   -> 64-weight slice j = h / 2: the low nibbles of its 16 bytes
 *                   are weights 16(h%2) .. +15 of group 2j, the high nibbles the
 *                   same weights of group 2j + 1; nibbles_to_u4 pairs adjacent
 *                   K positions (the Q4_0 pairing), giving two 8-byte stores at
 *                   B[sb, 2j, 8(h%2)] and B[sb, 2j + 1, 8(h%2)].
 * Codes are moved, never changed. Header lanes branch apart from qs lanes in
 * the same wave (1 in 9); both paths are short, the kernel stays memory bound
 * by design estimate (not a measurement). The tile's first superblock/chunk
 * phase is one 64-bit division by 9 per workgroup; lanes use 32-bit offsets.
 * ------------------------------------------------------------------------- */

constexpr int kQ4KChunksPerThread = 2;
constexpr uint32_t kQ4KChunksPerWorkgroup = kThreads * kQ4KChunksPerThread;
constexpr uint32_t kQ4KBBytes = ggml_prep::kQ4_KBlockElems / 2;  // 128
constexpr uint32_t kQ4KScaleBytes = ggml_prep::kQ4_KGroups * kScaleBytes;
constexpr uint32_t kQ4KAffineBytes = ggml_prep::kQ4_KHeaderBytes;
static_assert(kQ4KScaleBytes == 16 && kQ4KAffineBytes == 16,
              "one 16-byte store each");

typedef uint32_t U32x2 __attribute__((ext_vector_type(2)));
typedef U32x2 U32x2Dword __attribute__((aligned(4)));

__device__ __forceinline__ U32x4 q4k_scales_of_header(const U32x4& h) {
  uint32_t w[4], s[4];
  put4(w, h);
  ggml_prep::q4k_header_to_scales(w, s);
  return get4(s);
}

template <bool kFullTile>
__device__ __forceinline__ void convert_q4_k_chunk_tile(
    const unsigned char* __restrict__ src, unsigned char* __restrict__ b,
    unsigned char* __restrict__ scales, unsigned char* __restrict__ affine,
    uint64_t first_chunk, uint32_t lane, uint32_t valid) {
  // The tile's first chunk as (superblock, part); uniform.
  const uint64_t first_sb = first_chunk / ggml_prep::kQ4_KChunks;
  const uint32_t first_part = static_cast<uint32_t>(
      first_chunk - first_sb * ggml_prep::kQ4_KChunks);
  const unsigned char* tile_src = src + first_chunk * 16;
  U32x4 v[kQ4KChunksPerThread];
#pragma unroll
  for (int r = 0; r < kQ4KChunksPerThread; ++r) {
    const uint32_t idx = lane + r * kThreads;
    if (kFullTile || idx < valid)
      v[r] = *reinterpret_cast<const U32x4Dword*>(tile_src + idx * 16);
  }
#pragma unroll
  for (int r = 0; r < kQ4KChunksPerThread; ++r) {
    const uint32_t idx = lane + r * kThreads;
    if (kFullTile || idx < valid) {
      const uint32_t rel = first_part + idx;
      const uint32_t local_sb = rel / ggml_prep::kQ4_KChunks;
      const uint32_t part = rel - local_sb * ggml_prep::kQ4_KChunks;
      const uint64_t sb = first_sb + local_sb;
      if (part == 0) {
        *reinterpret_cast<U32x4Dword*>(affine + sb * kQ4KAffineBytes) = v[r];
        *reinterpret_cast<U32x4Dword*>(scales + sb * kQ4KScaleBytes) =
            q4k_scales_of_header(v[r]);
      } else {
        const ggml_prep::Dwords4 u =
            ggml_prep::nibbles_to_u4(v[r].x, v[r].y, v[r].z, v[r].w);
        unsigned char* q = b + sb * kQ4KBBytes + ggml_prep::q4k_chunk_b_offset(part);
        U32x2 lo, hi;
        lo.x = u.x;
        lo.y = u.y;
        hi.x = u.z;
        hi.y = u.w;
        *reinterpret_cast<U32x2Dword*>(q) = lo;
        *reinterpret_cast<U32x2Dword*>(q + 16) = hi;
      }
    }
  }
}

/* num_chunks >= 1, a multiple of 9. grid = ceil(num_chunks / tile); only the
 * last workgroup may be partial and bounds-checked. */
__global__ __launch_bounds__(kThreads) void ggml_q4_k_to_matmul_nbits_u4_kernel(
    const unsigned char* __restrict__ src, unsigned char* __restrict__ b,
    unsigned char* __restrict__ scales, unsigned char* __restrict__ affine,
    uint64_t num_chunks) {
  const uint64_t first = static_cast<uint64_t>(blockIdx.x) *
                         kQ4KChunksPerWorkgroup;
  const uint64_t remaining = num_chunks - first;
  if (remaining >= kQ4KChunksPerWorkgroup)
    convert_q4_k_chunk_tile<true>(src, b, scales, affine, first, threadIdx.x,
                                  kQ4KChunksPerWorkgroup);
  else
    convert_q4_k_chunk_tile<false>(src, b, scales, affine, first, threadIdx.x,
                                   static_cast<uint32_t>(remaining));
}

// What a format's source block holds and which MatMulNBits operands it
// becomes; the byte counts follow from these and the shape. affine_bytes is
// the per-source-block companion record (0: the format has none).
struct FormatGeometry {
  int64_t src_block_elems;
  size_t src_block_bytes;
  int64_t bits;
  int64_t block_size;
  size_t affine_bytes;
  uintptr_t src_alignment;
  uintptr_t scales_alignment;
};

bool geometry_for(int format, FormatGeometry* geo) {
  switch (format) {
  case HIP_MATMUL_NBITS_SRC_GGML_Q4_0:
    *geo = {kQ4_0BlockElems, kQ4_0BlockBytes, 4, kQ4_0BlockElems, 0, 2, 2};
    return true;
  case HIP_MATMUL_NBITS_SRC_GGML_Q8_0:
    *geo = {ggml_prep::kQ8_0BlockElems, ggml_prep::kQ8_0BlockBytes, 8,
            ggml_prep::kQ8_0BlockElems, 0, 2, 2};
    return true;
  case HIP_MATMUL_NBITS_SRC_GGML_Q4_K:
    *geo = {ggml_prep::kQ4_KBlockElems, ggml_prep::kQ4_KBlockBytes, 4, 32,
            kQ4KAffineBytes, 4, 4};
    return true;
  default:
    return false;
  }
}

// a * b when it fits size_t.
bool mul_size(size_t a, size_t b, size_t* out) {
  if (a != 0 && b > SIZE_MAX / a)
    return false;
  *out = a * b;
  return true;
}

struct ByteRange {
  uintptr_t begin;
  size_t bytes;
};

// The range must not wrap the address space, so the overlap test can add.
bool range_valid(ByteRange r) { return r.begin <= UINTPTR_MAX - r.bytes; }

bool ranges_overlap(ByteRange a, ByteRange b) {
  if (a.bytes == 0 || b.bytes == 0)
    return false;
  return a.begin < b.begin + b.bytes && b.begin < a.begin + a.bytes;
}

int launch_ggml_q4_0(hipStream_t stream, const void* src, void* B,
                     void* scales, uint64_t num_blocks) {
  const uint64_t head = lone_head_blocks(src);
  const uint64_t pairs = (num_blocks - head) / 2;
  uint64_t grid = (pairs + kPairsPerWorkgroup - 1) / kPairsPerWorkgroup;
  if (grid == 0)
    grid = 1; // only lone blocks
  if (grid > 0x7FFFFFFFu)
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  // Pair p's scales start at element head + 2p.
  const bool scale_pair_aligned =
      ((reinterpret_cast<uintptr_t>(scales) / kScaleBytes + head) & 1u) == 0;
  const unsigned char* src_bytes = static_cast<const unsigned char*>(src);
  unsigned char* b_bytes = static_cast<unsigned char*>(B);
  uint16_t* scale_elems = static_cast<uint16_t*>(scales);
  (void)hipGetLastError();
  if (scale_pair_aligned)
    hipLaunchKernelGGL(ggml_q4_0_to_matmul_nbits_u4_kernel<true>,
                       dim3(static_cast<unsigned>(grid)), dim3(kThreads), 0,
                       stream, src_bytes, b_bytes, scale_elems, num_blocks);
  else
    hipLaunchKernelGGL(ggml_q4_0_to_matmul_nbits_u4_kernel<false>,
                       dim3(static_cast<unsigned>(grid)), dim3(kThreads), 0,
                       stream, src_bytes, b_bytes, scale_elems, num_blocks);
  return hipGetLastError() == hipSuccess ? HIP_MATMUL_NBITS_PREPACK_SUCCESS
                                         : HIP_MATMUL_NBITS_PREPACK_HIP_ERROR;
}

int launch_ggml_q8_0(hipStream_t stream, const void* src, void* B,
                     void* scales, uint64_t num_blocks) {
  const uint64_t head = lone_head_blocks(src);
  const uint64_t pairs = (num_blocks - head) / 2;
  uint64_t grid = (pairs + kQ8PairsPerWorkgroup - 1) / kQ8PairsPerWorkgroup;
  if (grid == 0)
    grid = 1; // only lone blocks
  if (grid > 0x7FFFFFFFu)
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  const bool scale_pair_aligned =
      ((reinterpret_cast<uintptr_t>(scales) / kScaleBytes + head) & 1u) == 0;
  const unsigned char* src_bytes = static_cast<const unsigned char*>(src);
  unsigned char* b_bytes = static_cast<unsigned char*>(B);
  uint16_t* scale_elems = static_cast<uint16_t*>(scales);
  (void)hipGetLastError();
  if (scale_pair_aligned)
    hipLaunchKernelGGL(ggml_q8_0_to_matmul_nbits_u8_kernel<true>,
                       dim3(static_cast<unsigned>(grid)), dim3(kThreads), 0,
                       stream, src_bytes, b_bytes, scale_elems, num_blocks);
  else
    hipLaunchKernelGGL(ggml_q8_0_to_matmul_nbits_u8_kernel<false>,
                       dim3(static_cast<unsigned>(grid)), dim3(kThreads), 0,
                       stream, src_bytes, b_bytes, scale_elems, num_blocks);
  return hipGetLastError() == hipSuccess ? HIP_MATMUL_NBITS_PREPACK_SUCCESS
                                         : HIP_MATMUL_NBITS_PREPACK_HIP_ERROR;
}

int launch_ggml_q4_k(hipStream_t stream, const void* src, void* B,
                     void* scales, void* affine, uint64_t num_blocks) {
  const uint64_t chunks = num_blocks * ggml_prep::kQ4_KChunks;
  const uint64_t grid =
      (chunks + kQ4KChunksPerWorkgroup - 1) / kQ4KChunksPerWorkgroup;
  if (num_blocks > UINT64_MAX / ggml_prep::kQ4_KChunks || grid > 0x7FFFFFFFu)
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  (void)hipGetLastError();
  hipLaunchKernelGGL(ggml_q4_k_to_matmul_nbits_u4_kernel,
                     dim3(static_cast<unsigned>(grid)), dim3(kThreads), 0,
                     stream, static_cast<const unsigned char*>(src),
                     static_cast<unsigned char*>(B),
                     static_cast<unsigned char*>(scales),
                     static_cast<unsigned char*>(affine), chunks);
  return hipGetLastError() == hipSuccess ? HIP_MATMUL_NBITS_PREPACK_SUCCESS
                                         : HIP_MATMUL_NBITS_PREPACK_HIP_ERROR;
}

} // namespace

extern "C" int hip_matmul_nbits_prepack_query(
    int format, int64_t N, int64_t K,
    hip_matmul_nbits_prepack_layout_t* layout) {
  if (!layout)
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  FormatGeometry geo;
  if (!geometry_for(format, &geo))
    return HIP_MATMUL_NBITS_PREPACK_UNSUPPORTED;
  if (N < 0 || K < 0 || K % geo.src_block_elems != 0 ||
      K % geo.block_size != 0)
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;

  const size_t rows = static_cast<size_t>(N);
  const size_t src_blocks_per_row =
      static_cast<size_t>(K / geo.src_block_elems);
  const size_t groups_per_row = static_cast<size_t>(K / geo.block_size);
  const size_t blob_bytes =
      static_cast<size_t>(geo.block_size * geo.bits / 8);
  size_t src_blocks = 0, groups = 0;
  hip_matmul_nbits_prepack_layout_t result;
  result.bits = geo.bits;
  result.block_size = geo.block_size;
  // No implemented format carries zero points; one that does fills these
  // from its geometry (hip_matmul_nbits' zp_elem_size and operand size).
  result.zp_elem_size = 0;
  result.zero_points_bytes = 0;
  if (!mul_size(rows, src_blocks_per_row, &src_blocks) ||
      !mul_size(src_blocks, geo.src_block_bytes, &result.src_bytes) ||
      !mul_size(rows, groups_per_row, &groups) ||
      !mul_size(groups, blob_bytes, &result.b_bytes) ||
      !mul_size(groups, sizeof(uint16_t), &result.scales_bytes))
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  size_t affine = 0;
  if (!mul_size(src_blocks, geo.affine_bytes, &affine))
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  *layout = result;
  return HIP_MATMUL_NBITS_PREPACK_SUCCESS;
}

extern "C" int hip_matmul_nbits_prepack_affine_bytes(int format, int64_t N,
                                                     int64_t K,
                                                     size_t* affine_bytes) {
  if (!affine_bytes)
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  hip_matmul_nbits_prepack_layout_t layout;
  const int status = hip_matmul_nbits_prepack_query(format, N, K, &layout);
  if (status != HIP_MATMUL_NBITS_PREPACK_SUCCESS)
    return status;
  FormatGeometry geo;
  (void)geometry_for(format, &geo);
  // The query proved src_blocks * src_block_bytes fits; affine_bytes is no
  // larger than src_block_bytes.
  *affine_bytes = layout.src_bytes / geo.src_block_bytes * geo.affine_bytes;
  return HIP_MATMUL_NBITS_PREPACK_SUCCESS;
}

extern "C" int hip_matmul_nbits_prepack_ex(
    void* stream, int format, int64_t N, int64_t K, const void* src,
    size_t src_bytes, void* B, size_t b_bytes, void* scales,
    size_t scales_bytes, void* zero_points, size_t zero_points_bytes,
    void* affine, size_t affine_bytes) {
  hip_matmul_nbits_prepack_layout_t layout;
  const int status = hip_matmul_nbits_prepack_query(format, N, K, &layout);
  if (status != HIP_MATMUL_NBITS_PREPACK_SUCCESS)
    return status;
  FormatGeometry geo;
  (void)geometry_for(format, &geo);
  size_t need_affine = 0;
  (void)hip_matmul_nbits_prepack_affine_bytes(format, N, K, &need_affine);
  if (layout.src_bytes == 0)
    return HIP_MATMUL_NBITS_PREPACK_SUCCESS;

  if (layout.zp_elem_size == 0 && (zero_points || zero_points_bytes != 0))
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  // A format with affine records must produce them: B and scales alone are
  // not its weight. One without takes none.
  if (geo.affine_bytes == 0 ? (affine || affine_bytes != 0) : !affine)
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  if (!src || !B || !scales)
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  if (src_bytes < layout.src_bytes || b_bytes < layout.b_bytes ||
      scales_bytes < layout.scales_bytes || affine_bytes < need_affine)
    return HIP_MATMUL_NBITS_PREPACK_BUFFER_TOO_SMALL;

  const ByteRange in{reinterpret_cast<uintptr_t>(src), layout.src_bytes};
  const ByteRange out_b{reinterpret_cast<uintptr_t>(B), layout.b_bytes};
  const ByteRange out_s{reinterpret_cast<uintptr_t>(scales),
                        layout.scales_bytes};
  const ByteRange out_a{reinterpret_cast<uintptr_t>(affine), need_affine};
  if ((in.begin & (geo.src_alignment - 1)) || (out_b.begin & 3) ||
      (out_s.begin & (geo.scales_alignment - 1)) || (out_a.begin & 3))
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  if (!range_valid(in) || !range_valid(out_b) || !range_valid(out_s) ||
      !range_valid(out_a) || ranges_overlap(in, out_b) ||
      ranges_overlap(in, out_s) || ranges_overlap(out_b, out_s) ||
      ranges_overlap(in, out_a) || ranges_overlap(out_b, out_a) ||
      ranges_overlap(out_s, out_a))
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  switch (format) {
  case HIP_MATMUL_NBITS_SRC_GGML_Q4_0:
    return launch_ggml_q4_0(hip_stream, src, B, scales,
                            layout.src_bytes / kQ4_0BlockBytes);
  case HIP_MATMUL_NBITS_SRC_GGML_Q8_0:
    return launch_ggml_q8_0(hip_stream, src, B, scales,
                            layout.src_bytes / ggml_prep::kQ8_0BlockBytes);
  case HIP_MATMUL_NBITS_SRC_GGML_Q4_K:
    return launch_ggml_q4_k(hip_stream, src, B, scales, affine,
                            layout.src_bytes / ggml_prep::kQ4_KBlockBytes);
  default:
    return HIP_MATMUL_NBITS_PREPACK_UNSUPPORTED;
  }
}

extern "C" int hip_matmul_nbits_prepack(
    void* stream, int format, int64_t N, int64_t K, const void* src,
    size_t src_bytes, void* B, size_t b_bytes, void* scales,
    size_t scales_bytes, void* zero_points, size_t zero_points_bytes) {
  return hip_matmul_nbits_prepack_ex(stream, format, N, K, src, src_bytes, B,
                                     b_bytes, scales, scales_bytes,
                                     zero_points, zero_points_bytes, nullptr,
                                     0);
}
