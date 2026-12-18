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

// What a format's source block holds and which MatMulNBits operands it
// becomes; the byte counts follow from these and the shape.
struct FormatGeometry {
  int64_t src_block_elems;
  size_t src_block_bytes;
  int64_t bits;
  int64_t block_size;
};

bool geometry_for(int format, FormatGeometry* geo) {
  switch (format) {
  case HIP_MATMUL_NBITS_SRC_GGML_Q4_0:
    *geo = {kQ4_0BlockElems, kQ4_0BlockBytes, 4, kQ4_0BlockElems};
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
  *layout = result;
  return HIP_MATMUL_NBITS_PREPACK_SUCCESS;
}

extern "C" int hip_matmul_nbits_prepack(
    void* stream, int format, int64_t N, int64_t K, const void* src,
    size_t src_bytes, void* B, size_t b_bytes, void* scales,
    size_t scales_bytes, void* zero_points, size_t zero_points_bytes) {
  hip_matmul_nbits_prepack_layout_t layout;
  const int status = hip_matmul_nbits_prepack_query(format, N, K, &layout);
  if (status != HIP_MATMUL_NBITS_PREPACK_SUCCESS)
    return status;
  if (layout.src_bytes == 0)
    return HIP_MATMUL_NBITS_PREPACK_SUCCESS;

  if (layout.zp_elem_size == 0 && (zero_points || zero_points_bytes != 0))
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  if (!src || !B || !scales)
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  if (src_bytes < layout.src_bytes || b_bytes < layout.b_bytes ||
      scales_bytes < layout.scales_bytes)
    return HIP_MATMUL_NBITS_PREPACK_BUFFER_TOO_SMALL;

  const ByteRange in{reinterpret_cast<uintptr_t>(src), layout.src_bytes};
  const ByteRange out_b{reinterpret_cast<uintptr_t>(B), layout.b_bytes};
  const ByteRange out_s{reinterpret_cast<uintptr_t>(scales),
                        layout.scales_bytes};
  if ((in.begin & 1) || (out_b.begin & 3) || (out_s.begin & 1))
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;
  if (!range_valid(in) || !range_valid(out_b) || !range_valid(out_s) ||
      ranges_overlap(in, out_b) || ranges_overlap(in, out_s) ||
      ranges_overlap(out_b, out_s))
    return HIP_MATMUL_NBITS_PREPACK_INVALID_ARGUMENT;

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  switch (format) {
  case HIP_MATMUL_NBITS_SRC_GGML_Q4_0:
    return launch_ggml_q4_0(hip_stream, src, B, scales,
                            layout.src_bytes / kQ4_0BlockBytes);
  default:
    return HIP_MATMUL_NBITS_PREPACK_UNSUPPORTED;
  }
}
