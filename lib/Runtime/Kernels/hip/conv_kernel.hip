/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "hip_custom_kernels.h"
#include "hip_arch_compat.h"
#include "debug_log.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <utility>

// =============================================================================
// Conv — general forward convolution (1D / 2D / 3D spatial)
// =============================================================================
//
// Forward ONNX Conv over an (N, C_in, D_1[, D_2[, D_3]]) input against a
// (C_out, C_in/group, k_1[, k_2[, k_3]]) filter, with arbitrary stride,
// dilation, group and asymmetric padding, and the bias add fused in.
//
// Per group g, the convolution is a matrix product:
//
//   Y[n, g*M + m, o] = bias[g*M + m] + sum_{ic,kv} A[m, (ic,kv)] * B[(ic,kv), o]
//
//   M = C_out / group                 rows      (output channels in the group)
//   K = (C_in / group) * prod(kernel) contraction
//   N = prod(output spatial)          columns   (output positions)
//
// A is the filter, already laid out row-major as [M][K] inside the group, so it
// needs no gather at all. B is the im2col matrix, which is never materialised:
// each element is addressed straight out of the input as
//
//   x_j = o_j * stride_j - pad_begin_j + i_j * dilation_j
//
// and reads as zero when any x_j falls outside the input. That is what padding
// means, and it is why only pad_begin appears in the ABI -- pad_end shows up
// only in the output extent, which the caller passes in.
//
// Three kernels, because the shapes that matter are three different problems:
//
//   conv_wmma   -- fp16, large output-channel count. Runs the same blocked GEMM
//                  as conv_tiled but on the matrix cores. This exists because
//                  the part cannot reach MIOpen's throughput any other way: at
//                  16 WGPs and 2.7 GHz the scalar FMA ceiling is ~11 TFLOP/s,
//                  and MIOpen measures above that on the Whisper 1D shapes, so
//                  it is provably on the matrix cores too.
//
//   conv_tiled  -- the same blocking with scalar FMAs, for fp32 and bf16 and
//                  for fp16 shapes too small for the WMMA tiles. A BM x BN
//                  output tile per block, staged through LDS in BK-deep slices,
//                  with a TM x TN register tile per thread. The register tile
//                  is what keeps the inner loop compute-bound rather than
//                  load-bound: TM+TN LDS reads feed TM*TN multiply-adds.
//
//   conv_direct -- one thread per output element. Used when M is too small to
//                  fill a tile row block, which is the depthwise and narrow
//                  grouped case (M == 1 for depthwise): there the tiled kernel
//                  would compute a whole row block to keep one row of it, and
//                  there is no output-channel reuse for a register tile to
//                  exploit anyway.
//
// Accumulation is always float, whatever the storage dtype, so fp16 and bf16
// convolutions do not lose the reduction to rounding -- K reaches into the
// thousands on the Whisper 1D shapes.
//
// The second thing that decides this kernel's speed, after the arithmetic, is
// the index math around the im2col gather: every staged element has to turn a
// flat contraction index into a channel and a kernel tap, and a flat output
// index into spatial coordinates. Both are divisions by runtime values, and
// with native 64-bit division that is hundreds of cycles against a few cycles
// of useful work. Hence FastDiv below, and hence the staging assignments are
// chosen so that everything that can be hoisted out of the reduction loop is.

namespace {

// ---------------------------------------------------------------------------
// Division by a runtime constant, without dividing
// ---------------------------------------------------------------------------
//
// The GPU has no integer divide, so `a / b` with a runtime b expands inline to
// a long reciprocal-refinement sequence -- and to a far longer one for 64-bit
// operands. Every divisor here (kernel volume, spatial extents) is fixed for
// the whole launch, so each one is turned on the host into a multiply-high and
// a shift.
//
// Valid for numerators below 2^31. Both numerators used here -- a contraction
// index below K and an output position below prod(output spatial) -- are
// bounded by tensor extents that must already fit in memory, so this is not a
// practical restriction. Address arithmetic stays 64-bit; only the division
// narrows.
struct FastDiv {
  uint32_t mul; // 0 => a pure shift (divisor is a power of two)
  uint32_t shr;
};

__device__ __forceinline__ uint32_t fastDiv(uint32_t n, FastDiv d) {
  return d.mul ? (__umulhi(n, d.mul) >> d.shr) : (n >> d.shr);
}

static FastDiv makeFastDiv(int64_t denom) {
  const uint32_t d = static_cast<uint32_t>(denom < 1 ? 1 : denom);
  FastDiv r{0u, 0u};
  uint32_t l = 0;
  while ((1u << l) < d)
    ++l; // ceil(log2(d))
  if ((1u << l) == d) {
    r.shr = l; // exact power of two, including d == 1
    return r;
  }
  const uint32_t p = 31 + l;
  r.mul = static_cast<uint32_t>(((1ull << p) + d - 1) / d);
  r.shr = p - 32;
  return r;
}

// ---------------------------------------------------------------------------
// dtype conversion
// ---------------------------------------------------------------------------

template <typename T> __device__ __forceinline__ float to_float(T v);
template <> __device__ __forceinline__ float to_float<float>(float v) {
  return v;
}
template <> __device__ __forceinline__ float to_float<__half>(__half v) {
  return __half2float(v);
}
template <>
__device__ __forceinline__ float to_float<hip_bfloat16>(hip_bfloat16 v) {
  return static_cast<float>(v);
}

template <typename T> __device__ __forceinline__ T from_float(float v);
template <> __device__ __forceinline__ float from_float<float>(float v) {
  return v;
}
template <> __device__ __forceinline__ __half from_float<__half>(float v) {
  return __float2half(v);
}
template <>
__device__ __forceinline__ hip_bfloat16 from_float<hip_bfloat16>(float v) {
  return hip_bfloat16(v);
}

// ---------------------------------------------------------------------------
// Problem descriptor
//
// Passed by value so the kernels take one argument instead of thirty, and so
// the derived quantities (volumes, per-group extents) are computed once on the
// host rather than by every thread.
// ---------------------------------------------------------------------------

struct ConvParams {
  int64_t N;         // batch
  int64_t Cin, Cout; // total channels
  int64_t group;
  int64_t CinPerGroup, MPerGroup;

  int32_t in0i, in1i, in2i; // input spatial extents, for the bounds test
  int64_t in0, in1, in2;    // input spatial extents (unused axes = 1)
  int64_t out0, out1, out2; // output spatial extents (unused axes = 1)
  int64_t k0, k1, k2;
  int64_t s0, s1, s2;
  int64_t p0, p1, p2; // pad_begin only; pad_end is implied by out_d*
  int64_t d0, d1, d2;

  int64_t kvol;     // k0*k1*k2
  int64_t K;        // CinPerGroup * kvol
  int64_t Nout;     // out0*out1*out2
  int64_t inPlane;  // in0*in1*in2 (elements per input channel)
  int64_t k1k2;     // k1*k2
  int64_t out1out2; // out1*out2

  // Reciprocals of the five divisors the index decode needs.
  FastDiv rKvol, rK1k2, rK2, rOut1out2, rOut2;

  // The innermost spatial axis: the one whose coordinate advances by a single
  // element of `lin` per output position, which is what lets a run of adjacent
  // columns of the im2col matrix be read as one contiguous vector. It is axis
  // spatial_rank-1, and it has unit stride in `lin` because the caller fills the
  // unused trailing axes with extent 1. `innerVec` is set only when a run is
  // actually contiguous, i.e. when that axis has stride 1.
  int32_t innerAxis;  // 0, 1 or 2
  int32_t innerIni;   // input extent of that axis, for the bounds test
  int64_t innerOut;   // output extent of that axis: where a run breaks
  FastDiv rInnerOut;
  int32_t innerVec;   // nonzero when the vectorised stage is usable

  // Tile-grid geometry for the block swizzle below. Depends on the tile shape,
  // so it is filled in per launch rather than with the rest of the descriptor.
  int32_t nBlkM, nBlkN;
  int32_t gmLog2; // log2 of the swizzle group height
  FastDiv rGroupSpan;

  // Window kernel only: its column blocks tile the output plane in two
  // dimensions rather than along the flattened position axis, so a block index
  // has to split back into a row and a column of that 2-D grid.
  int32_t nBlkW;
  FastDiv rBlkW;
  FastDiv rBlkM; // 3x3 window kernel's unswizzled row-block-fastest order

  // Split-K: the reduction is cut into kSplit slices of kChunk taps (a
  // multiple of the tile's BK), one per blockIdx.y. Each writes a partial sum
  // to the workspace and conv_splitk_reduce_kernel adds them. 0 or 1 = no
  // split. Honoured by conv_tiled_kernel and conv_wmma_kernel, and by
  // conv_window_kernel, whose chunk counts input channels (a multiple of the
  // WMMA depth) rather than taps.
  int32_t kSplit;
  int64_t kChunk;
};

// The input coordinate that kernel tap (0,0,0) of an output position reads.
// May be negative when pad_begin > 0. `lin` is the same point as a flat offset
// within the channel, which is what makes the split in KSlice below work.
struct PosOrigin {
  int32_t x0, x1, x2;
  int64_t lin; // (x0*in1 + x1)*in2 + x2
};

__device__ __forceinline__ PosOrigin decodeOrigin(const ConvParams &pr,
                                                  int64_t o) {
  const uint32_t ou = static_cast<uint32_t>(o);
  const uint32_t o0 = fastDiv(ou, pr.rOut1out2);
  const uint32_t r = ou - o0 * static_cast<uint32_t>(pr.out1out2);
  const uint32_t o1 = fastDiv(r, pr.rOut2);
  const uint32_t o2 = r - o1 * static_cast<uint32_t>(pr.out2);
  PosOrigin org;
  org.x0 = static_cast<int32_t>(static_cast<int64_t>(o0) * pr.s0 - pr.p0);
  org.x1 = static_cast<int32_t>(static_cast<int64_t>(o1) * pr.s1 - pr.p1);
  org.x2 = static_cast<int32_t>(static_cast<int64_t>(o2) * pr.s2 - pr.p2);
  org.lin = (static_cast<int64_t>(org.x0) * pr.in1 + org.x1) * pr.in2 + org.x2;
  return org;
}

// ---------------------------------------------------------------------------
// The im2col address, split by what it depends on
// ---------------------------------------------------------------------------
//
// An im2col element is B[(ic, tap), o] = x[ic, org(o) + tap*dilation], whose
// flat offset within the batch/group is
//
//   ic*inPlane + ((org.x0 + c0)*in1 + (org.x1 + c1))*in2 + (org.x2 + c2)
//
// writing c_j for tap_j*dilation_j. That expression is linear in the
// coordinates, so it splits exactly into a part that depends only on the
// contraction index and a part that depends only on the output position:
//
//   off(ic, tap)  = ic*inPlane + (c0*in1 + c1)*in2 + c2
//   org.lin(o)    = (org.x0*in1 + org.x1)*in2 + org.x2
//
// Both halves are loop-invariant in the staging loops -- the position half over
// the reduction, the contraction half across the block's columns -- and the
// second is already hoisted. Hoisting the first is what KSlice is for, and it
// matters because *every thread staging the same k recomputes the same value*:
// with BN=128 columns per slice, the three divisions and three 64-bit
// multiplies below were being done 128 times over for one result. Computing
// each slice once per block instead leaves the per-element gather with three
// adds and a bounds test, and no multiply or division at all.
//
// The tap coordinates have to survive into the gather because the bounds test
// is per position: whether a tap is inside the input depends on the column.
struct KSlice {
  int64_t off;
  int32_t c0, c1, c2;
};

// The contraction half, for one contraction index. A `kidx` past the end of the
// contraction is a zero-padded column, which is expressed as a tap that the
// bounds test is guaranteed to reject.
//
// The staging loops walk a whole BK-deep slice whether or not the contraction
// has that many taps left, so this sentinel is on the live path for every
// K % BK != 0 shape and it has to reject for *every* output position, not just
// the interior ones. gatherSplit tests `org.x0 + c0` against in0i, and
// decodeOrigin gives org.x0 = o0*s0 - p0 with o0 >= 0, so org.x0 >= -p0. A bare
// `c0 = in0i` therefore lands back inside the input on the leading padded rows
// (x0 = in0i - p0 < in0i), and the gather reads org.lin elements *before* the
// tensor -- an out-of-bounds read that faults on ESRGAN, whose head conv is the
// one shape in the model with K = 27. Adding pad_begin restores the invariant
// org.x0 + c0 >= -p0 + in0i + p0 = in0i for all positions. Negative pads (a
// crop) only push org.x0 further positive, so clamping at zero is safe there.
__device__ __forceinline__ KSlice makeKSlice(const ConvParams &pr,
                                             int64_t kidx) {
  KSlice s;
  if (kidx >= pr.K) {
    s.off = 0;
    s.c0 = pr.in0i + static_cast<int32_t>(pr.p0 > 0 ? pr.p0 : 0);
    s.c1 = 0;
    s.c2 = 0;
    return s;
  }
  const uint32_t ku = static_cast<uint32_t>(kidx);
  const uint32_t ic = fastDiv(ku, pr.rKvol);
  const uint32_t kr = ku - ic * static_cast<uint32_t>(pr.kvol);
  const uint32_t i0 = fastDiv(kr, pr.rK1k2);
  const uint32_t kr2 = kr - i0 * static_cast<uint32_t>(pr.k1k2);
  const uint32_t i1 = fastDiv(kr2, pr.rK2);
  const uint32_t i2 = kr2 - i1 * static_cast<uint32_t>(pr.k2);

  s.c0 = static_cast<int32_t>(i0 * static_cast<uint32_t>(pr.d0));
  s.c1 = static_cast<int32_t>(i1 * static_cast<uint32_t>(pr.d1));
  s.c2 = static_cast<int32_t>(i2 * static_cast<uint32_t>(pr.d2));
  s.off = static_cast<int64_t>(ic) * pr.inPlane +
          (static_cast<int64_t>(s.c0) * pr.in1 + s.c1) * pr.in2 + s.c2;
  return s;
}

// One im2col element, given both halves of its address. Out-of-bounds taps read
// as zero, which is what padding means. `xChan` already carries the batch and
// group part of the address.
template <typename T>
__device__ __forceinline__ float gatherSplit(const T *__restrict__ xChan,
                                             const ConvParams &pr,
                                             const PosOrigin &org,
                                             const KSlice &ks) {
  const int32_t x0 = org.x0 + ks.c0;
  if (x0 < 0 || x0 >= pr.in0i) return 0.0f;
  const int32_t x1 = org.x1 + ks.c1;
  if (x1 < 0 || x1 >= pr.in1i) return 0.0f;
  const int32_t x2 = org.x2 + ks.c2;
  if (x2 < 0 || x2 >= pr.in2i) return 0.0f;
  return to_float<T>(xChan[org.lin + ks.off]);
}

// The same bounds test as gatherSplit, but with the innermost axis held back.
//
// A run of adjacent columns shares its outer coordinates and walks the inner one
// by one element per column, so splitting the test this way lets the vectorised
// stage below do the outer two axes once for the whole run and the inner axis
// with a compare per element -- no per-column origin, no per-column address.
// The switch is on a launch-uniform field, so it costs a scalar branch.
__device__ __forceinline__ void boundsRun(const ConvParams &pr,
                                          const PosOrigin &org,
                                          const KSlice &ks, bool &outerOk,
                                          int32_t &xi) {
  const int32_t x0 = org.x0 + ks.c0;
  const int32_t x1 = org.x1 + ks.c1;
  const int32_t x2 = org.x2 + ks.c2;
  const bool ok0 = x0 >= 0 && x0 < pr.in0i;
  const bool ok1 = x1 >= 0 && x1 < pr.in1i;
  const bool ok2 = x2 >= 0 && x2 < pr.in2i;
  switch (pr.innerAxis) {
  case 0:
    outerOk = ok1 && ok2;
    xi = x0;
    break;
  case 1:
    outerOk = ok0 && ok2;
    xi = x1;
    break;
  default:
    outerOk = ok0 && ok1;
    xi = x2;
    break;
  }
}

// One im2col element B[(ic, kv), o], decoding the contraction index on the
// spot. Only the direct kernel wants this: there every thread holds a different
// output position, so there is nothing to share a decode with.
template <typename T>
__device__ __forceinline__ float gatherB(const T *__restrict__ xChan,
                                         const ConvParams &pr,
                                         const PosOrigin &org, int64_t kidx) {
  return gatherSplit<T>(xChan, pr, org, makeKSlice(pr, kidx));
}

// The batch/group base of the input, and of the filter, for one block.
__device__ __forceinline__ void blockBases(const ConvParams &pr, int64_t z,
                                           int64_t &nbatch, int64_t &g) {
  nbatch = z / pr.group;
  g = z - nbatch * pr.group;
}

// ---------------------------------------------------------------------------
// Block swizzle — which output tile a block owns
// ---------------------------------------------------------------------------
//
// This is the difference between the tiled kernels being DRAM-bound and being
// cache-bound, and on the Whisper 1D shapes it is worth more than every other
// tuning knob in this file combined.
//
// A block reads a BM-row slice of the filter and a BN-column slice of the
// im2col matrix. Two blocks in the same tile row share the whole filter slice;
// two in the same tile column share the whole im2col slice. Per BK-deep step
// each slice is only a few KB, so if the blocks that are resident together
// cover a compact square of the tile grid, one DRAM read of a slice serves
// every block in its row or column and the rest hit L2. If they cover a long
// thin strip, one of the two operands is re-fetched from DRAM by every block.
//
// The natural dispatch order is exactly that thin strip: with the tile grid
// mapped to (blockIdx.x = column, blockIdx.y = row), blocks launch x-major, so
// the resident set is a handful of full tile rows -- good sharing of the
// filter, almost none of the im2col matrix. On whisper_l1 that costs ~350 MB of
// traffic against ~21 MB of unique data.
//
// So the tile grid is flattened into blockIdx.x and walked in column-major
// groups of kGroupM rows instead: kGroupM consecutive blocks share an im2col
// slice, and successive groups walk across the columns sharing filter slices.
// kGroupM is a power of two so the group-local split is a mask and a shift, and
// only the group index costs a (reciprocal) division.
//
// The last group is left ragged rather than clamped -- clamping would need a
// division by a runtime group height. The blocks above nBlkM exit immediately,
// which costs at most gm-1 empty blocks per tile column; capping gm at the
// number of tile rows keeps that bounded for the short-and-wide shapes, where a
// fixed height would launch a mostly-empty grid.

constexpr int kGroupM = 8;

// Tile-grid extent to launch in x. Rounds the tile rows up to a whole number of
// groups, so every launched pid decodes to a group-local row.
static inline unsigned swizzledGridX(const ConvParams &pr) {
  const int64_t gm = 1 << pr.gmLog2;
  return static_cast<unsigned>(((pr.nBlkM + gm - 1) / gm) * gm * pr.nBlkN);
}

// False when this block is one of the ragged tail's empty ones.
__device__ __forceinline__ bool swizzledTile(const ConvParams &pr, int &blkM,
                                             int &blkN) {
  const uint32_t pid = blockIdx.x;
  const uint32_t span = static_cast<uint32_t>(pr.nBlkN) << pr.gmLog2;
  const uint32_t groupId = fastDiv(pid, pr.rGroupSpan);
  const uint32_t inGroup = pid - groupId * span;
  const uint32_t gmMask = (1u << pr.gmLog2) - 1u;
  blkM = static_cast<int>((groupId << pr.gmLog2) + (inGroup & gmMask));
  blkN = static_cast<int>(inGroup >> pr.gmLog2);
  return blkM < pr.nBlkM;
}

// Fill in the swizzle geometry for a grid of nBlkM row blocks by nBlkN column
// blocks, however the caller arrived at the column count.
static inline ConvParams withBlockGrid(ConvParams pr, int64_t bm,
                                       int64_t nBlkN) {
  pr.nBlkM = static_cast<int32_t>((pr.MPerGroup + bm - 1) / bm);
  pr.nBlkN = static_cast<int32_t>(nBlkN);
  // Largest power of two that is both <= kGroupM and <= the tile rows.
  int lg = 0;
  while ((1 << (lg + 1)) <= kGroupM && (1 << (lg + 1)) <= pr.nBlkM) ++lg;
  pr.gmLog2 = lg;
  pr.rGroupSpan =
      makeFastDiv(static_cast<int64_t>(pr.nBlkN) << lg);
  return pr;
}

// Fill in the tile-grid geometry the swizzle needs for one tile shape.
static inline ConvParams withTileGrid(ConvParams pr, int64_t bm, int64_t bn) {
  return withBlockGrid(pr, bm, (pr.Nout + bn - 1) / bn);
}

// The same, for the window kernel's 2-D output tile. Its column blocks are a
// th x tw rectangle of the output plane, not a run of bn flattened positions,
// because the whole point of the kernel is to stage the input those positions
// read -- and that is a rectangle only if the output tile is one.
static inline ConvParams withWindowGrid(ConvParams pr, int64_t bm, int64_t th,
                                        int64_t tw) {
  const int64_t nh = (pr.out0 + th - 1) / th;
  const int64_t nw = (pr.out1 + tw - 1) / tw;
  pr.nBlkW = static_cast<int32_t>(nw);
  pr.rBlkW = makeFastDiv(nw);
  return withBlockGrid(pr, bm, nh * nw);
}

// The 3x3 window kernel walks its grid row block fastest, unswizzled: every
// block restages its own input window, so the row blocks of one tile want to
// be resident together and read it once. The grouped swizzle splits them,
// because its group height is a power of two and the row block count usually
// is not.
static inline ConvParams withWindow3x3Grid(ConvParams pr, int64_t bm,
                                           int64_t th, int64_t tw) {
  pr = withWindowGrid(pr, bm, th, tw);
  pr.rBlkM = makeFastDiv(pr.nBlkM);
  return pr;
}

// ---------------------------------------------------------------------------
// Scalar tiled kernel
// ---------------------------------------------------------------------------
//
// The two staging loops are deliberately assigned differently, because the two
// operands are laid out differently and each wants the axis it is contiguous
// along to run across the wavefront:
//
//   * The filter is [M][K] row-major, so a thread takes a contiguous run of K
//     for one output channel. Assigning threads down M instead would make
//     neighbouring lanes read addresses K apart -- one memory transaction per
//     lane, for a tile that is read every slice.
//   * The im2col matrix is contiguous along the output position (for unit
//     stride), so a thread takes one position and walks K. That also lets the
//     position decode -- the expensive half of the address math -- be hoisted
//     out of the reduction loop entirely.
//
// Both then write LDS transposed into k-major order, which is what the inner
// loop wants: a fixed k, contiguous in the tile index, so TM and TN reads
// vectorise.

// One im2col element with no data-dependent branch: the load is always issued
// (the address is clamped to 0 when the tap is padding or the column is past
// the end) and the result selected, so a group of these can be in flight
// together instead of each waiting on its own bounds test.
template <typename T>
__device__ __forceinline__ float
gatherMasked(const T *__restrict__ xChan, const ConvParams &pr,
             const PosOrigin &org, const KSlice &ks, bool colValid) {
  const int32_t x0 = org.x0 + ks.c0;
  const int32_t x1 = org.x1 + ks.c1;
  const int32_t x2 = org.x2 + ks.c2;
  const bool ok = colValid & (x0 >= 0) & (x0 < pr.in0i) & (x1 >= 0) &
                  (x1 < pr.in1i) & (x2 >= 0) & (x2 < pr.in2i);
  const int64_t addr = ok ? (org.lin + ks.off) : 0;
  const float v = to_float<T>(xChan[addr]);
  return ok ? v : 0.0f;
}

template <typename T, int BM, int BN, int BK, int TM, int TN>
__global__ __launch_bounds__((BM / TM) * (BN / TN)) void
conv_tiled_kernel(const T *__restrict__ x, const T *__restrict__ w,
                  const T *__restrict__ bias, T *__restrict__ y,
                  float *__restrict__ ws, ConvParams pr) {
  constexpr int kThreads = (BM / TM) * (BN / TN);
  static_assert(kThreads % BN == 0, "B column tiling");
  static_assert((BK * BM) % kThreads == 0 && (BK * BN) % kThreads == 0,
                "stage tiling");
  // Per-thread filter run length, and the resulting threads-per-row. The
  // identity kThreads * kVecA == BK * BM makes the block cover exactly BM
  // rows, so no row is loaded twice and none is missed.
  constexpr int kVecA = (BK * BM) / kThreads;
  constexpr int kRowThreadsA = BK / kVecA;
  static_assert(kVecA <= BK && BK % kVecA == 0, "filter run divides BK");

  // Both tiles are double-buffered: one half is read by the arithmetic while the
  // other is written with the next slice, so a slice costs one barrier. 16-byte
  // aligned so the inner loop's TM/TN-wide reads compile to ds_load_b128 rather
  // than pairs of ds_load_2addr_b32.
  __shared__ __attribute__((aligned(16))) float As[2][BK][BM]; // filter, k-major
  __shared__ __attribute__((aligned(16))) float Bs[2][BK][BN]; // im2col
  // The contraction half of the im2col address, one entry per k in the slice,
  // decoded once for the whole block. Slice s uses ks[s & 1], so the decode of
  // the slice after next overlaps this slice's arithmetic.
  __shared__ KSlice ks[2][BK];

  const int tid = threadIdx.x;
  int blkM, blkN;
  if (!swizzledTile(pr, blkM, blkN)) return;
  const int64_t n0 = static_cast<int64_t>(blkN) * BN; // first position
  const int64_t m0 = static_cast<int64_t>(blkM) * BM; // first channel
  int64_t nbatch, g;
  blockBases(pr, blockIdx.z, nbatch, g);
  // The slice of the reduction this block covers. Chunks are multiples of BK,
  // so no slice straddles two blocks' ranges and nothing is summed twice.
  const bool split = pr.kSplit > 1;
  const int splitIdx = split ? static_cast<int>(blockIdx.y) : 0;
  const int64_t kBeg = split ? splitIdx * pr.kChunk : 0;
  const int64_t kEnd =
      split ? (kBeg + pr.kChunk < pr.K ? kBeg + pr.kChunk : pr.K) : pr.K;

  // Filter staging: one contiguous run of K per thread, resolved once.
  const int rowA = tid / kRowThreadsA;
  const int kOffA = (tid % kRowThreadsA) * kVecA;
  const int64_t mRowA = m0 + rowA;
  const bool rowValidA = mRowA < pr.MPerGroup;
  const int64_t wRowBase = (g * pr.MPerGroup + mRowA) * pr.K;

  // im2col staging: column -> output position -> input origin, also once.
  constexpr int kLoadsB = (BK * BN) / kThreads;
  constexpr int kStepB = kThreads / BN;
  const int colB = tid % BN;
  const int kkB = tid / BN;
  const int64_t oPos = n0 + colB;
  const bool colValid = oPos < pr.Nout;
  const PosOrigin org = colValid ? decodeOrigin(pr, oPos) : PosOrigin{0, 0, 0};
  const T *xChan = x + (nbatch * pr.Cin + g * pr.CinPerGroup) * pr.inPlane;

  const int ty = tid / (BN / TN); // register-tile row block
  const int tx = tid % (BN / TN); // register-tile column block
  const int aOff = ty * TM;
  const int bOff = tx * TN;

  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

  // Software pipeline. The next slice is fetched into registers before the
  // arithmetic on this one starts and written to the other half of LDS after
  // it, so the global-load latency that used to sit exposed at the top of every
  // iteration overlaps the multiply-adds. Loads past the end of the reduction
  // are masked rather than skipped (see gatherMasked), so they carry no branch.
  float aReg[kVecA];
  float bReg[kLoadsB];
  const int64_t nSlices = (kEnd - kBeg + BK - 1) / BK;

  const auto loadSlice = [&](int64_t kBase, int ksBuf) {
    const int64_t wBase = wRowBase + kBase + kOffA;
    const int64_t kRem = pr.K - kBase - kOffA; // taps left in this thread's run
#pragma unroll
    for (int i = 0; i < kVecA; ++i) {
      const bool ok = rowValidA && i < kRem;
      const float v = to_float<T>(w[ok ? wBase + i : 0]);
      aReg[i] = ok ? v : 0.0f;
    }
#pragma unroll
    for (int l = 0; l < kLoadsB; ++l)
      bReg[l] = gatherMasked<T>(xChan, pr, org, ks[ksBuf][kkB + l * kStepB],
                                colValid);
  };
  const auto storeSlice = [&](int buf) {
#pragma unroll
    for (int i = 0; i < kVecA; ++i) As[buf][kOffA + i][rowA] = aReg[i];
#pragma unroll
    for (int l = 0; l < kLoadsB; ++l) Bs[buf][kkB + l * kStepB][colB] = bReg[l];
  };

  if (tid < BK) {
    ks[0][tid] = makeKSlice(pr, kBeg + tid);
    ks[1][tid] = makeKSlice(pr, kBeg + BK + tid);
  }
  __syncthreads();
  loadSlice(kBeg, 0);
  storeSlice(0);
  __syncthreads();

  for (int64_t s = 0; s < nSlices; ++s) {
    const int cur = static_cast<int>(s & 1);
    const bool hasNext = s + 1 < nSlices;
    if (hasNext) loadSlice(kBeg + (s + 1) * BK, cur ^ 1);

    // Unrolled by eight, not fully. Each unrolled step needs TM+TN live LDS
    // reads, and the scheduler hoists them to cover the ds_read latency, so
    // peak pressure is the unroll factor times TM+TN on top of the TM*TN
    // accumulator and the prefetch registers. A full unroll of the 8x8 tile
    // does not fit and spills the accumulator to scratch.
#pragma unroll 8
    for (int kk = 0; kk < BK; ++kk) {
      float a[TM], b[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) a[i] = As[cur][kk][aOff + i];
#pragma unroll
      for (int j = 0; j < TN; ++j) b[j] = Bs[cur][kk][bOff + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] += a[i] * b[j];
    }
    if (tid < BK) ks[cur][tid] = makeKSlice(pr, kBeg + (s + 2) * BK + tid);
    if (hasNext) storeSlice(cur ^ 1);
    __syncthreads();
  }

  if (split) {
    // Partial sum, no bias: ws is [split][N][Cout][Nout]. The reduce kernel
    // adds the slices in a fixed order, so the result is deterministic.
    const int64_t total = pr.N * pr.Cout * pr.Nout;
    float *wsb = ws + splitIdx * total + nbatch * pr.Cout * pr.Nout;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
      const int64_t m = m0 + aOff + i;
      if (m >= pr.MPerGroup) break;
      float *row = wsb + (g * pr.MPerGroup + m) * pr.Nout;
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        const int64_t o = n0 + bOff + j;
        if (o >= pr.Nout) break;
        row[o] = acc[i][j];
      }
    }
    return;
  }

  // Store, folding in the bias. Both loops are unrolled so that acc[i][j] is
  // indexed statically: with the early-exit `break`s the compiler otherwise
  // keeps the loops rolled, addresses the accumulator tile dynamically, and
  // moves all of it to scratch memory.
  const int64_t yBatchBase = nbatch * pr.Cout * pr.Nout;
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int64_t m = m0 + aOff + i;
    if (m >= pr.MPerGroup) break;
    const int64_t oc = g * pr.MPerGroup + m;
    const float bv = bias ? to_float<T>(bias[oc]) : 0.0f;
    T *row = y + yBatchBase + oc * pr.Nout;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
      const int64_t o = n0 + bOff + j;
      if (o >= pr.Nout) break;
      row[o] = from_float<T>(acc[i][j] + bv);
    }
  }
}

// ---------------------------------------------------------------------------
// WMMA tiled kernel (fp16)
// ---------------------------------------------------------------------------

// One WMMA A/B fragment. Its width is HIPDNN_WMMA_FRAG_ELEMS: 16 on gfx11, 8
// on the gfx12-style encoding gfx117x and gfx12xx use (see hip_arch_compat.h).
typedef _Float16 half16
    __attribute__((ext_vector_type(HIPDNN_WMMA_FRAG_ELEMS)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));

// The im2col gather lands on arbitrary element offsets, so a run of eight is
// only 2-byte aligned. Saying so lets the backend pick a wide load it can
// actually use instead of assuming 16 and being wrong.
typedef _Float16 half8u
    __attribute__((ext_vector_type(8), aligned(alignof(_Float16))));

// Eight consecutive input elements from `base`, or zeros where that would leave
// the region `p` addresses. The caller's per-element mask decides what is
// actually used, so this only has to avoid the illegal read: the wide path is
// taken whenever the whole run is inside the region, which is everywhere except
// the handful of blocks straddling its first or last elements.
//
// `span` is the whole group's channels, not one plane. The offset handed in
// carries the input-channel term from KSlice::off, so it walks past the first
// plane as the contraction advances.
__device__ __forceinline__ half8 loadRun8(const _Float16 *__restrict__ p,
                                          int64_t base, int64_t span) {
  if (base >= 0 && base + 8 <= span)
    return *reinterpret_cast<const half8u *>(p + base);
  half8 v;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int64_t idx = base + i;
    v[i] = (idx >= 0 && idx < span) ? p[idx] : static_cast<_Float16>(0.0f);
  }
  return v;
}

// Where neither WMMA encoding exists, trap: this file still has to compile for
// other architectures, and a silent wrong answer is worse than an abort that
// names the reason.
#if !HIPDNN_HAS_WMMA
static __device__ __forceinline__ float8 conv_wmma_unavailable(half16, half16,
                                                              float8 c) {
  __builtin_trap();
  return c;
}
#undef HIPDNN_WMMA_F32_16X16X16_F16
#define HIPDNN_WMMA_F32_16X16X16_F16(a, b, c)                                  \
  conv_wmma_unavailable((a), (b), (c))
#endif

constexpr int kWmma = 16; // 16x16x16 tile, so BK is fixed at 16

// This lane's A or B fragment out of a K-contiguous LDS row: all 16 k on gfx11,
// where both lane halves carry the same data, or the half of them selected by
// `pair` on the gfx12-style encoding. Either way it is 16-byte reads at a 0- or
// 16-byte offset, so the rows' alignment carries over.
__device__ __forceinline__ half16 loadWmmaFrag(const _Float16 *row, int pair) {
  half16 f;
  const _Float16 *p = row + hipdnn_wmma_k_off(pair);
#pragma unroll
  for (int h = 0; h < HIPDNN_WMMA_FRAG_ELEMS / 8; ++h)
    *(reinterpret_cast<half8 *>(&f) + h) =
        *reinterpret_cast<const half8 *>(p + 8 * h);
  return f;
}

// The blocked GEMM again, with the register tile replaced by WMMA fragments.
// Lane % 16 is the M row of A and the N column of B and C; which K run a lane
// loads and which output rows it holds depend on the encoding, and come from
// loadWmmaFrag and hipdnn_wmma_acc_row.
//
// The LDS tiles are stored K-contiguous (`[tile][BK + pad]`) rather than
// K-major as in the scalar kernel, because a fragment is a run of consecutive K
// for one row or column -- that way loading one is 16-byte reads instead of
// 2-byte ones. The padding is what keeps that from serialising: it
// makes the row stride an odd multiple of 16 bytes, so the 32 lanes of a
// fragment load land on 32 distinct banks.
// VEC selects the vectorised im2col stage. It is a template parameter rather
// than a branch so that only one of the two sets of hoisted per-thread origins
// is materialised into registers.
template <int BM, int BN, int WM, int WN, bool VEC>
__global__ __launch_bounds__((BM / (WM * kWmma)) * (BN / (WN * kWmma)) * 32)
void conv_wmma_kernel(const __half *__restrict__ x,
                      const __half *__restrict__ w,
                      const __half *__restrict__ bias, __half *__restrict__ y,
                      float *__restrict__ ws, ConvParams pr) {
  constexpr int kWavesM = BM / (WM * kWmma);
  constexpr int kWavesN = BN / (WN * kWmma);
  constexpr int kThreads = kWavesM * kWavesN * 32;
  constexpr int kLdsK = kWmma + 8; // 24 halves = 48 B: 16-byte aligned, odd
  static_assert((BM * kWmma) % kThreads == 0, "A stage tiling");
  static_assert((BN * kWmma) % kThreads == 0, "B stage tiling");
  static_assert(kThreads % BN == 0, "B column tiling");

  // Vectorised stage geometry: eight columns per item, one item per lane, so a
  // wave covers 8*32 = 256 columns of one contraction slice per instruction.
  constexpr int kVecB = 8;
  constexpr int kColGroups = BN / kVecB;
  constexpr int kVecItems = kColGroups * kWmma;
  static_assert(!VEC || BN % kVecB == 0, "B vector tiling");
  static_assert(!VEC || kVecItems % kThreads == 0, "B vector items");
  // Kept well-formed for the tiles that decline the vectorised stage, where
  // these are dead but still have to compile.
  constexpr int kItemsB = kVecItems >= kThreads ? kVecItems / kThreads : 1;
  constexpr int kStepKK = kThreads >= kColGroups ? kThreads / kColGroups : 1;

  // Bs carries an extra 8 halves every 8 columns, and the row base below is
  // what applies it. Without the skew the vectorised stage -- where one lane
  // writes eight consecutive columns -- puts all 32 lanes of a wave on a single
  // LDS bank: eight rows of 48 bytes is 384, exactly three 128-byte bank
  // cycles, so the per-lane stride lands on bank 0 every time. That conflict is
  // worth more than the wide loads win, and measured as such (esrgan 64->32 at
  // 250x250: 1.14 ms with it, 0.56 ms without).
  //
  // Skewing to 400 bytes spreads a wave over eight banks -- the same 4-way
  // conflict the one-column-per-lane stage already lives with, and the best
  // available while rows stay 16-byte aligned, which the fragment loads need.
  // 8 halves is 16 bytes, so alignment survives.
  constexpr int kBsSkew = 8;
  static_assert(BN % 8 == 0, "Bs skew granularity");
  __shared__ _Float16 As[BM][kLdsK];
  __shared__ __align__(16) _Float16 Bs[BN * kLdsK + (BN / 8) * kBsSkew];
  __shared__ KSlice ks[2][kWmma]; // see conv_tiled_kernel

  // Start of a column's contraction slice in Bs, in halves.
  const auto bsRow = [](int c) { return c * kLdsK + (c >> 3) * kBsSkew; };

  const int tid = threadIdx.x;
  const int wave = tid / 32;
  const int lane16 = tid % kWmma;
  const int pair = (tid % 32) / kWmma;
  const int waveM = wave / kWavesN;
  const int waveN = wave % kWavesN;

  int blkM, blkN;
  if (!swizzledTile(pr, blkM, blkN)) return;
  const int64_t n0 = static_cast<int64_t>(blkN) * BN;
  const int64_t m0 = static_cast<int64_t>(blkM) * BM;
  int64_t nbatch, g;
  blockBases(pr, blockIdx.z, nbatch, g);
  // This block's slice of the reduction (split-K). Chunks are multiples of the
  // 16-tap WMMA depth, so slices never overlap.
  const bool split = pr.kSplit > 1;
  const int64_t kBeg = split ? static_cast<int64_t>(blockIdx.y) * pr.kChunk : 0;
  const int64_t kEnd =
      split ? (kBeg + pr.kChunk < pr.K ? kBeg + pr.kChunk : pr.K) : pr.K;

  // Filter staging: contiguous run of K per row, as in the scalar kernel.
  constexpr int kVecA = (BM * kWmma) / kThreads;
  constexpr int kRowThreadsA = kWmma / kVecA;
  const int rowA = tid / kRowThreadsA;
  const int kOffA = (tid % kRowThreadsA) * kVecA;
  const bool rowValidA = m0 + rowA < pr.MPerGroup;
  const int64_t wRowBase = (g * pr.MPerGroup + m0 + rowA) * pr.K;

  // im2col staging: one output position per thread, coalesced across lanes.
  constexpr int kLoadsB = (BN * kWmma) / kThreads;
  constexpr int kStepB = kThreads / BN;
  const int colB = tid % BN;
  const int kkB = tid / BN;
  const int64_t oPos = n0 + colB;
  const bool colValid = oPos < pr.Nout;
  const PosOrigin org =
      (!VEC && colValid) ? decodeOrigin(pr, oPos) : PosOrigin{0, 0, 0};
  const __half *xChan =
      x + (nbatch * pr.Cin + g * pr.CinPerGroup) * pr.inPlane;

  // Vectorised stage, hoisted. A group of eight columns is contiguous in the
  // input until it reaches the end of an output row, so it is at most two runs,
  // and both are found once here rather than per contraction slice. Holding two
  // origins and a split point costs a few registers and removes the per-column
  // address arithmetic from the inner loop entirely.
  const int cgB = tid % kColGroups;
  const int kkVec = tid / kColGroups;
  const int64_t oVec = n0 + static_cast<int64_t>(cgB) * kVecB;
  int nValid = 0, splitB = kVecB;
  PosOrigin orgA{0, 0, 0}, orgB{0, 0, 0};
  if (VEC) {
    const int64_t rem = pr.Nout - oVec;
    nValid = rem <= 0 ? 0 : (rem < kVecB ? static_cast<int>(rem) : kVecB);
    if (nValid > 0) {
      const uint32_t ov = static_cast<uint32_t>(oVec);
      const uint32_t row = fastDiv(ov, pr.rInnerOut);
      const int inRow =
          static_cast<int>(ov - row * static_cast<uint32_t>(pr.innerOut));
      const int toEnd = static_cast<int>(pr.innerOut) - inRow;
      splitB = toEnd < kVecB ? toEnd : kVecB;
      orgA = decodeOrigin(pr, oVec);
      if (splitB < nValid) orgB = decodeOrigin(pr, oVec + splitB);
    }
  }
  const _Float16 *xChanF = reinterpret_cast<const _Float16 *>(xChan);
  // xChan is the base of this group's channels, so a gather may legally reach
  // anywhere in them -- KSlice::off carries the input-channel term.
  const int64_t xSpan = pr.CinPerGroup * pr.inPlane;

  float8 acc[WM][WN];
#pragma unroll
  for (int i = 0; i < WM; ++i)
#pragma unroll
    for (int j = 0; j < WN; ++j) acc[i][j] = (float8)0.0f;

  int cur = 0;
  if (tid < kWmma) ks[0][tid] = makeKSlice(pr, kBeg + tid);
  __syncthreads();

  for (int64_t kBase = kBeg; kBase < kEnd; kBase += kWmma) {
    const int64_t wBase = wRowBase + kBase + kOffA;
    const int64_t kRem = pr.K - kBase - kOffA;
#pragma unroll
    for (int i = 0; i < kVecA; ++i)
      As[rowA][kOffA + i] =
          (rowValidA && i < kRem) ? static_cast<_Float16>(w[wBase + i])
                                  : static_cast<_Float16>(0.0f);

    if (VEC) {
#pragma unroll
      for (int l = 0; l < kItemsB; ++l) {
        const int kk = kkVec + l * kStepKK;
        const KSlice s = ks[cur][kk];
        // The two runs share the slice, so both bounds tests reduce to an outer
        // predicate plus the innermost coordinate of the run's first column.
        bool outerA, outerB;
        int32_t xiA, xiB;
        boundsRun(pr, orgA, s, outerA, xiA);
        boundsRun(pr, orgB, s, outerB, xiB);
        // Predicated, not unconditional: a run only spills into a second one at
        // the end of an output row, so across a wave a single lane needs run 2
        // and the rest need nothing. Inactive lanes issue no memory request, so
        // guarding this is the difference between fetching the tile once and
        // fetching it twice -- and the stage is bandwidth-bound, so fetching it
        // twice costs exactly what it sounds like.
        const half8 zero8 = static_cast<half8>(0.0f);
        const half8 v1 = nValid > 0 ? loadRun8(xChanF, orgA.lin + s.off, xSpan)
                                    : zero8;
        // Run 2 is shifted so that column i still sits at base + i.
        const half8 v2 =
            splitB < nValid
                ? loadRun8(xChanF, orgB.lin + s.off - splitB, xSpan)
                : zero8;
#pragma unroll
        for (int i = 0; i < kVecB; ++i) {
          const bool useA = i < splitB;
          const int32_t xi = useA ? xiA + i : xiB + (i - splitB);
          const bool ok = i < nValid && (useA ? outerA : outerB) && xi >= 0 &&
                          xi < pr.innerIni;
          Bs[bsRow(cgB * kVecB + i) + kk] =
              ok ? (useA ? v1[i] : v2[i]) : static_cast<_Float16>(0.0f);
        }
      }
    } else {
#pragma unroll
      for (int l = 0; l < kLoadsB; ++l) {
        const int kk = kkB + l * kStepB;
        Bs[bsRow(colB) + kk] =
            colValid ? static_cast<_Float16>(
                           gatherSplit<__half>(xChan, pr, org, ks[cur][kk]))
                     : static_cast<_Float16>(0.0f);
      }
    }
    __syncthreads();

    half16 aFrag[WM], bFrag[WN];
#pragma unroll
    for (int i = 0; i < WM; ++i)
      aFrag[i] = loadWmmaFrag(
          &As[waveM * WM * kWmma + i * kWmma + lane16][0], pair);
#pragma unroll
    for (int j = 0; j < WN; ++j)
      bFrag[j] = loadWmmaFrag(
          &Bs[bsRow(waveN * WN * kWmma + j * kWmma + lane16)], pair);
#pragma unroll
    for (int i = 0; i < WM; ++i)
#pragma unroll
      for (int j = 0; j < WN; ++j)
        acc[i][j] = HIPDNN_WMMA_F32_16X16X16_F16(aFrag[i], bFrag[j], acc[i][j]);
    if (tid < kWmma) ks[cur ^ 1][tid] = makeKSlice(pr, kBase + kWmma + tid);
    __syncthreads();
    cur ^= 1;
  }

  if (split) {
    // Partial sum, no bias: ws is [split][N][Cout][Nout], added by
    // conv_splitk_reduce_kernel.
    const int64_t total = pr.N * pr.Cout * pr.Nout;
    float *wsb = ws + static_cast<int64_t>(blockIdx.y) * total +
                 nbatch * pr.Cout * pr.Nout;
#pragma unroll
    for (int i = 0; i < WM; ++i) {
#pragma unroll
      for (int j = 0; j < WN; ++j) {
        const int64_t o = n0 + waveN * WN * kWmma + j * kWmma + lane16;
        if (o >= pr.Nout) continue;
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int64_t m = m0 + waveM * WM * kWmma + i * kWmma +
                            hipdnn_wmma_acc_row(pair, e);
          if (m >= pr.MPerGroup) continue;
          wsb[(g * pr.MPerGroup + m) * pr.Nout + o] = acc[i][j][e];
        }
      }
    }
    return;
  }

  const int64_t yBatchBase = nbatch * pr.Cout * pr.Nout;
#pragma unroll
  for (int i = 0; i < WM; ++i) {
#pragma unroll
    for (int j = 0; j < WN; ++j) {
      const int64_t o = n0 + waveN * WN * kWmma + j * kWmma + lane16;
      if (o >= pr.Nout) continue;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int64_t m = m0 + waveM * WM * kWmma + i * kWmma +
                          hipdnn_wmma_acc_row(pair, e);
        if (m >= pr.MPerGroup) continue;
        const int64_t oc = g * pr.MPerGroup + m;
        const float bv = bias ? to_float<__half>(bias[oc]) : 0.0f;
        y[yBatchBase + oc * pr.Nout + o] = from_float<__half>(acc[i][j][e] + bv);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Window-staging WMMA kernel (fp16, 2-D, unit stride and dilation)
// ---------------------------------------------------------------------------
//
// Every kernel above reads the input through the im2col matrix, and the im2col
// matrix has each input element in it once per kernel tap. A 3x3 therefore
// reads the input nine times, once more for every tile row, and none of that
// traffic is recoverable from cache once the feature map is larger than L2.
// esrgan is the shape where that is the whole cost: its five RRDB convolutions
// sit at 71% of the memory roofline moving 5.6x-8.6x their irreducible bytes,
// so no amount of arithmetic or occupancy can move them and only fewer bytes
// can.
//
// So this kernel stages the *input* instead of the im2col matrix. A block owns
// a TH x TW rectangle of the output plane, reads the (TH+k0-1) x (TW+k1-1)
// input window those outputs need once per channel slice, and then computes all
// kvol taps out of LDS. The read amplification stops being kvol and becomes the
// halo ratio: at 8x32 with a 3x3 that is 10*34/(8*32) = 1.33x against 9x.
//
// Three things fall out of staging the window rather than the matrix, and they
// are why this is a separate kernel rather than a flag on conv_wmma_kernel:
//
//   * Padding is resolved once, at staging time. A window element outside the
//     input is written as zero, so the inner loop has no bounds test at all --
//     where conv_wmma_kernel tests every element of every tap.
//   * The contraction is reordered. A WMMA step contracts 16 consecutive k, and
//     the 16 that are cheap to read here are 16 *channels* at one tap, not 16
//     entries of the flattened (channel, tap) axis. So the k loop runs taps
//     outside and channel slices inside, and the window is staged once per
//     slice and reused by every tap.
//   * The filter is read strided. A[m][(ic, tap)] for 16 consecutive ic at one
//     tap steps by kvol, so the A stage gives up its contiguous run. The filter
//     is small and L2-resident -- 221 KB for esrgan's largest -- and the input
//     is not, so that is the right trade.
//
// Scoped to fp16, rank 2, unit stride and unit dilation, and kernel extents up
// to KMAX. Stride and dilation are what fix the window extent at compile time,
// which is what lets it be an LDS array; the ladder enforces all of it.

template <int BM, int TH, int TW, int WM, int WN, int KMAX>
__global__
__launch_bounds__((BM / (WM * kWmma)) * ((TH * TW) / (WN * kWmma)) * 32) void
conv_window_kernel(const __half *__restrict__ x, const __half *__restrict__ w,
                   const __half *__restrict__ bias, __half *__restrict__ y,
                   float *__restrict__ ws, ConvParams pr) {
  constexpr int BN = TH * TW;
  constexpr int kWavesM = BM / (WM * kWmma);
  constexpr int kWavesN = BN / (WN * kWmma);
  constexpr int kThreads = kWavesM * kWavesN * 32;
  // 24 halves = 48 B per contraction slice: 16-byte aligned so the fragment
  // loads stay wide, and an odd multiple of 16 so that the 32 lanes of one
  // fragment load spread over all 32 banks. See conv_wmma_kernel.
  constexpr int kLdsK = kWmma + 8;
  constexpr int WH = TH + KMAX - 1; // window rows, at the largest tap extent
  constexpr int WW = TW + KMAX - 1; // window columns
  static_assert(BM % (WM * kWmma) == 0, "M wave tiling");
  static_assert(BN % (WN * kWmma) == 0, "N wave tiling");
  static_assert((BM * kWmma) % kThreads == 0, "A stage tiling");
  // A fragment's 16 lanes must lie in one row of the output tile, or the
  // window column they read is not lane + constant.
  static_assert(TW % kWmma == 0, "fragment inside a tile row");

  // The window is indexed [row][col][channel], channel innermost, because that
  // is the axis a fragment reads 16 of. The input is [channel][row][col], so
  // the staging loop below transposes: it reads along col and writes along
  // channel.
  __shared__ __align__(16) _Float16 win[WH * WW * kLdsK];
  // Double-buffered, so a tap can stage its filter slice while the previous
  // tap's fragment reads are still in flight. The alternative is a second
  // barrier per tap, and there are kvol taps per channel slice against one
  // window staging, so that barrier is the one worth removing.
  __shared__ _Float16 As[2][BM][kLdsK];

  const int tid = threadIdx.x;
  const int wave = tid / 32;
  const int lane16 = tid % kWmma;
  const int pair = (tid % 32) / kWmma;
  const int waveM = wave / kWavesN;
  const int waveN = wave % kWavesN;

  int blkM, blkN;
  if (!swizzledTile(pr, blkM, blkN)) return;
  const int bh = static_cast<int>(fastDiv(static_cast<uint32_t>(blkN), pr.rBlkW));
  const int bw = blkN - bh * pr.nBlkW;
  const int64_t m0 = static_cast<int64_t>(blkM) * BM;
  const int64_t oh0 = static_cast<int64_t>(bh) * TH; // output tile origin
  const int64_t ow0 = static_cast<int64_t>(bw) * TW;
  int64_t nbatch, g;
  blockBases(pr, blockIdx.z, nbatch, g);
  // This block's slice of the reduction (split-K). The window kernel's outer
  // loop runs over channel slices, so here kChunk counts input channels, in
  // multiples of the 16-channel WMMA depth.
  const bool split = pr.kSplit > 1;
  const int64_t cBeg = split ? static_cast<int64_t>(blockIdx.y) * pr.kChunk : 0;
  const int64_t cEnd = split ? (cBeg + pr.kChunk < pr.CinPerGroup
                                    ? cBeg + pr.kChunk
                                    : pr.CinPerGroup)
                              : pr.CinPerGroup;

  // Input window origin. Unit stride and dilation, so an output at (oh, ow)
  // reads input rows oh - p0 + tr for tr in [0, k0), and the whole tile's
  // reads are the rectangle starting here.
  const int64_t wr0 = oh0 - pr.p0;
  const int64_t wc0 = ow0 - pr.p1;
  const _Float16 *xg = reinterpret_cast<const _Float16 *>(x) +
                       (nbatch * pr.Cin + g * pr.CinPerGroup) * pr.inPlane;

  // Window staging assignment: consecutive threads take consecutive window
  // columns, so the global read is a contiguous run of WW elements per row.
  // The LDS write is the strided side of the transpose, which is the right way
  // round -- the window is written once per channel slice and read kvol times.
  constexpr int kWinElems = kWmma * WH * WW;

  // Filter staging, as in conv_wmma_kernel but at a stride: for one tap the 16
  // contraction entries are 16 channels, which sit kvol apart in the filter.
  constexpr int kVecA = (BM * kWmma) / kThreads;
  constexpr int kRowThreadsA = kWmma / kVecA;
  const int rowA = tid / kRowThreadsA;
  const int kOffA = (tid % kRowThreadsA) * kVecA;
  const bool rowValidA = m0 + rowA < pr.MPerGroup;
  const int64_t wRowBase = (g * pr.MPerGroup + m0 + rowA) * pr.K;

  float8 acc[WM][WN];
#pragma unroll
  for (int i = 0; i < WM; ++i)
#pragma unroll
    for (int j = 0; j < WN; ++j) acc[i][j] = (float8)0.0f;

  const int32_t k0 = static_cast<int32_t>(pr.k0);
  const int32_t k1 = static_cast<int32_t>(pr.k1);
  const int32_t wh = TH + k0 - 1;
  const int32_t ww = TW + k1 - 1;

  int buf = 0;
  for (int64_t c0 = cBeg; c0 < cEnd; c0 += kWmma) {
    // Stage the window for this channel slice. Out-of-input elements are
    // written as zero, which is what padding means and what removes the bounds
    // test from every tap below.
    __syncthreads(); // every tap of the previous slice has finished with win
    for (int idx = tid; idx < kWinElems; idx += kThreads) {
      const int e = idx / (WH * WW);
      const int rem = idx - e * (WH * WW);
      const int wr = rem / WW;
      const int wc = rem - wr * WW;
      _Float16 v = static_cast<_Float16>(0.0f);
      if (wr < wh && wc < ww && c0 + e < pr.CinPerGroup) {
        const int64_t r = wr0 + wr, c = wc0 + wc;
        if (r >= 0 && r < pr.in0i && c >= 0 && c < pr.in1i)
          v = xg[(c0 + e) * pr.inPlane + r * pr.in1 + c];
      }
      win[(wr * WW + wc) * kLdsK + e] = v;
    }

    for (int32_t t = 0; t < k0 * k1; ++t) {
      const int32_t tr = t / k1, tc = t - tr * k1;
      // Filter slice for this (tap, channel-slice), staged k-contiguous.
      const int64_t wBase = wRowBase + (c0 + kOffA) * pr.kvol + t;
#pragma unroll
      for (int i = 0; i < kVecA; ++i) {
        const int64_t ic = c0 + kOffA + i;
        As[buf][rowA][kOffA + i] =
            (rowValidA && ic < pr.CinPerGroup)
                ? static_cast<_Float16>(w[wBase + i * pr.kvol])
                : static_cast<_Float16>(0.0f);
      }
      __syncthreads();

      half16 aFrag[WM], bFrag[WN];
#pragma unroll
      for (int i = 0; i < WM; ++i)
        aFrag[i] = loadWmmaFrag(
            &As[buf][waveM * WM * kWmma + i * kWmma + lane16][0], pair);
#pragma unroll
      for (int j = 0; j < WN; ++j) {
        // This lane's output position inside the tile, and the window element
        // its tap reads. TW % 16 == 0 keeps all 16 lanes of the fragment in one
        // tile row, so the row term is uniform and only the column varies.
        const int n = waveN * WN * kWmma + j * kWmma + lane16;
        const int oh = n / TW, ow = n - oh * TW;
        bFrag[j] =
            loadWmmaFrag(&win[((oh + tr) * WW + (ow + tc)) * kLdsK], pair);
      }
#pragma unroll
      for (int i = 0; i < WM; ++i)
#pragma unroll
        for (int j = 0; j < WN; ++j)
          acc[i][j] =
              HIPDNN_WMMA_F32_16X16X16_F16(aFrag[i], bFrag[j], acc[i][j]);
      buf ^= 1; // next tap stages the buffer this one is not reading
    }
  }

  if (split) {
    // Partial sum, no bias: ws is [split][N][Cout][Nout], added by
    // conv_splitk_reduce_kernel.
    const int64_t total = pr.N * pr.Cout * pr.Nout;
    float *wsb = ws + static_cast<int64_t>(blockIdx.y) * total +
                 nbatch * pr.Cout * pr.Nout;
#pragma unroll
    for (int j = 0; j < WN; ++j) {
      const int n = waveN * WN * kWmma + j * kWmma + lane16;
      const int64_t oh = oh0 + n / TW, ow = ow0 + (n % TW);
      if (oh >= pr.out0 || ow >= pr.out1) continue;
      const int64_t o = oh * pr.out1 + ow;
#pragma unroll
      for (int i = 0; i < WM; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int64_t m = m0 + waveM * WM * kWmma + i * kWmma +
                            hipdnn_wmma_acc_row(pair, e);
          if (m >= pr.MPerGroup) continue;
          wsb[(g * pr.MPerGroup + m) * pr.Nout + o] = acc[i][j][e];
        }
      }
    }
    return;
  }

  const int64_t yBatchBase = nbatch * pr.Cout * pr.Nout;
#pragma unroll
  for (int j = 0; j < WN; ++j) {
    const int n = waveN * WN * kWmma + j * kWmma + lane16;
    const int64_t oh = oh0 + n / TW, ow = ow0 + (n % TW);
    if (oh >= pr.out0 || ow >= pr.out1) continue;
    const int64_t o = oh * pr.out1 + ow;
#pragma unroll
    for (int i = 0; i < WM; ++i) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int64_t m = m0 + waveM * WM * kWmma + i * kWmma +
                          hipdnn_wmma_acc_row(pair, e);
        if (m >= pr.MPerGroup) continue;
        const int64_t oc = g * pr.MPerGroup + m;
        const float bv = bias ? to_float<__half>(bias[oc]) : 0.0f;
        y[yBatchBase + oc * pr.Nout + o] = from_float<__half>(acc[i][j][e] + bv);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 3x3 window kernel (fp16, 2-D, unit stride and dilation, pad 1, group 1)
// ---------------------------------------------------------------------------
//
// conv_window_kernel specialised to the 3x3 "same" convolution. It differs in
// three ways:
//
//   * A block owns the same output tile in IMGS consecutive images. With one
//     image per block, a map smaller than the tile leaves most of its columns
//     off the map and every image re-reads the whole filter; packing images
//     fills the tile and shares one filter read between them.
//   * For one tap the 16 contraction entries are 16 channels nine elements
//     apart, but a 16-channel slice of one filter row is 144 contiguous halves.
//     It is read as 16-byte vectors once per slice, transposed to [m][tap][c]
//     in LDS, and all nine taps run off that one stage.
//   * A wave holds WM x WN fragments. WM = 1 keeps register use low enough
//     for more waves to be resident; WM = 2 reuses each window fragment twice,
//     and lets a 128-row block halve the window re-reads across output
//     channels without a thread count whose register cap forces spills.
//   * With PF, the next slice's filter and window are read into registers as
//     soon as the current slice is published to LDS, so their global latency
//     overlaps the current slice's nine taps instead of stalling the next
//     slice's staging. The block's two stages stay single-buffered; the
//     registers are the second buffer, and they cost occupancy.
//   * With SPLIT, blockIdx.y takes a chunk of kChunk input channels (a
//     multiple of the slice) and writes its partial sum, without bias, to ws
//     as [split][N][Cout][Nout] for conv_splitk_reduce_kernel. It is a
//     template parameter so that the unsplit kernels carry none of it.
//
// The input window is staged a window row segment at a time: TW/8 runs of eight
// (16-byte loads; W % 8 == 0 and TW % 8 == 0 keep a run inside one input row or
// wholly off the map) plus the two halo columns. window3x3Eligible enforces the
// shape constraints.

constexpr int kWin3Taps = 9;

template <int BM, int TH, int TW, int IMGS, int WM, int WN, bool PF,
          bool SPLIT>
__global__ __launch_bounds__((BM / (WM * kWmma)) *
                             ((IMGS * TH * TW) / (WN * kWmma)) * 32) void
conv_window3x3_kernel(const __half *__restrict__ x,
                      const __half *__restrict__ w,
                      const __half *__restrict__ bias, __half *__restrict__ y,
                      float *__restrict__ ws, ConvParams pr) {
  constexpr int kTile = TH * TW;
  constexpr int BN = IMGS * kTile;
  constexpr int kWavesM = BM / (WM * kWmma);
  constexpr int kWavesN = BN / (WN * kWmma);
  constexpr int kThreads = kWavesM * kWavesN * 32;
  constexpr int kLdsK = kWmma + 8; // see conv_window_kernel
  constexpr int WH = TH + 2, WW = TW + 2;
  static_assert(BM % (WM * kWmma) == 0, "M wave tiling");
  static_assert(BN % (WN * kWmma) == 0, "N wave tiling");
  static_assert(kTile % kWmma == 0, "a fragment stays inside one image");
  static_assert(TW % 8 == 0, "window rows are staged in runs of eight");
  constexpr int kVecA = kWmma * kWin3Taps / 8;
  constexpr int kAItems = BM * kVecA;
  constexpr int kAPer = (kAItems + kThreads - 1) / kThreads;
  constexpr int kSeg = TW / 8 + 2;
  constexpr int kWItems = IMGS * kWmma * WH * kSeg;
  constexpr int kWPer = (kWItems + kThreads - 1) / kThreads;

  __shared__ __align__(16) _Float16 win[IMGS][WH][WW][kLdsK];
  // Taps are packed 16 apart and only the row is padded, so a 128-row stage
  // and the window fit in LDS together; the row skew alone keeps the fragment
  // reads off a common bank.
  constexpr int kARow = kWin3Taps * kWmma + 8;
  __shared__ __align__(16) _Float16 As[BM][kARow];

  const int tid = threadIdx.x;
  const int wave = tid / 32;
  const int lane16 = tid % kWmma;
  const int pair = (tid % 32) / kWmma;
  const int waveM = wave / kWavesN;
  const int waveN = wave % kWavesN;

  const int blkN = static_cast<int>(fastDiv(blockIdx.x, pr.rBlkM));
  const int blkM = static_cast<int>(blockIdx.x) - blkN * pr.nBlkM;
  const int bh = static_cast<int>(fastDiv(static_cast<uint32_t>(blkN), pr.rBlkW));
  const int bw = blkN - bh * pr.nBlkW;
  const int64_t m0 = static_cast<int64_t>(blkM) * BM;
  const int32_t oh0 = bh * TH, ow0 = bw * TW;
  const int64_t n0 = static_cast<int64_t>(blockIdx.z) * IMGS;
  const int32_t H = pr.in0i, W = pr.in1i;
  const _Float16 *xh = reinterpret_cast<const _Float16 *>(x);
  const _Float16 *wh = reinterpret_cast<const _Float16 *>(w);

  const auto fetchA = [&](int64_t c0, int v) {
    const int r = v / kVecA, q = v % kVecA;
    half8 val = static_cast<half8>(0.0f);
    if (v < kAItems && m0 + r < pr.MPerGroup)
      val = *reinterpret_cast<const half8 *>(wh + (m0 + r) * pr.K +
                                             c0 * kWin3Taps + q * 8);
    return val;
  };
  const auto putA = [&](int v, half8 val) {
    const int r = v / kVecA, q = v % kVecA;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const int k = q * 8 + e;
      As[r][(k % kWin3Taps) * kWmma + k / kWin3Taps] = val[e];
    }
  };
  // A halo item carries its one element in lane 0 of the vector.
  const auto fetchW = [&](int64_t c0, int idx) {
    const int s = idx % kSeg;
    const int wr = (idx / kSeg) % WH;
    const int c = (idx / (kSeg * WH)) % kWmma;
    const int img = idx / (kSeg * WH * kWmma);
    const int32_t r = oh0 - 1 + wr;
    const bool rowOk = idx < kWItems && n0 + img < pr.N && r >= 0 && r < H;
    // An offset, not a pointer: off a row or past the batch it would point
    // outside the input.
    const int64_t off = ((n0 + img) * pr.Cin + c0 + c) * pr.inPlane +
                        static_cast<int64_t>(r) * pr.in1;
    half8 v = static_cast<half8>(0.0f);
    if (s < TW / 8) {
      const int32_t col = ow0 + s * 8;
      if (rowOk && col < W)
        v = *reinterpret_cast<const half8 *>(xh + off + col);
    } else {
      const int32_t col = ow0 - 1 + (s == TW / 8 ? 0 : WW - 1);
      if (rowOk && col >= 0 && col < W) v[0] = xh[off + col];
    }
    return v;
  };
  const auto putW = [&](int idx, half8 v) {
    const int s = idx % kSeg;
    const int wr = (idx / kSeg) % WH;
    const int c = (idx / (kSeg * WH)) % kWmma;
    const int img = idx / (kSeg * WH * kWmma);
    if (s < TW / 8) {
#pragma unroll
      for (int e = 0; e < 8; ++e) win[img][wr][1 + s * 8 + e][c] = v[e];
    } else {
      win[img][wr][s == TW / 8 ? 0 : WW - 1][c] = v[0];
    }
  };

  half8 aReg[PF ? kAPer : 1];
  half8 wReg[PF ? kWPer : 1];
  const auto prefetch = [&](int64_t c0) {
#pragma unroll
    for (int i = 0; i < kAPer; ++i) aReg[i] = fetchA(c0, tid + i * kThreads);
#pragma unroll
    for (int i = 0; i < kWPer; ++i) wReg[i] = fetchW(c0, tid + i * kThreads);
  };
  // Without prefetch each item is stored as soon as it lands, so the loop
  // does not hold a slice's worth of registers. It does not go through
  // fetchA/putA and fetchW/putW: through them the 8x40 strip compiled to 40
  // more index instructions and ran 2-3% slower.
  const auto stage = [&](int64_t c0) {
    if constexpr (PF) {
#pragma unroll
      for (int i = 0; i < kAPer; ++i)
        if (tid + i * kThreads < kAItems) putA(tid + i * kThreads, aReg[i]);
#pragma unroll
      for (int i = 0; i < kWPer; ++i)
        if (tid + i * kThreads < kWItems) putW(tid + i * kThreads, wReg[i]);
    } else {
      for (int v = tid; v < kAItems; v += kThreads) {
        const int r = v / kVecA, q = v - (v / kVecA) * kVecA;
        half8 val = static_cast<half8>(0.0f);
        if (m0 + r < pr.MPerGroup)
          val = *reinterpret_cast<const half8 *>(wh + (m0 + r) * pr.K +
                                                 c0 * kWin3Taps + q * 8);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const int k = q * 8 + e;
          As[r][(k % kWin3Taps) * kWmma + k / kWin3Taps] = val[e];
        }
      }
      for (int idx = tid; idx < kWItems; idx += kThreads) {
        const int s = idx % kSeg;
        const int wr = (idx / kSeg) % WH;
        const int c = (idx / (kSeg * WH)) % kWmma;
        const int img = idx / (kSeg * WH * kWmma);
        const int32_t r = oh0 - 1 + wr;
        const bool rowOk = n0 + img < pr.N && r >= 0 && r < H;
        const int64_t off = ((n0 + img) * pr.Cin + c0 + c) * pr.inPlane +
                            static_cast<int64_t>(r) * pr.in1;
        if (s < TW / 8) {
          const int32_t col = ow0 + s * 8;
          half8 v = static_cast<half8>(0.0f);
          if (rowOk && col < W)
            v = *reinterpret_cast<const half8 *>(xh + off + col);
#pragma unroll
          for (int e = 0; e < 8; ++e) win[img][wr][1 + s * 8 + e][c] = v[e];
        } else {
          const int wc = s == TW / 8 ? 0 : WW - 1;
          const int32_t col = ow0 - 1 + wc;
          win[img][wr][wc][c] = (rowOk && col >= 0 && col < W)
                                    ? xh[off + col]
                                    : static_cast<_Float16>(0.0f);
        }
      }
    }
  };

  float8 acc[WM][WN];
#pragma unroll
  for (int i = 0; i < WM; ++i)
#pragma unroll
    for (int j = 0; j < WN; ++j) acc[i][j] = (float8)0.0f;

  const int64_t cBeg = SPLIT ? static_cast<int64_t>(blockIdx.y) * pr.kChunk : 0;
  const int64_t cEnd =
      SPLIT && cBeg + pr.kChunk < pr.Cin ? cBeg + pr.kChunk : pr.Cin;
  if constexpr (PF) prefetch(cBeg);
  for (int64_t c0 = cBeg; c0 < cEnd; c0 += kWmma) {
    __syncthreads(); // every tap of the previous slice is done with both stages
    stage(c0);
    __syncthreads();
    if constexpr (PF)
      if (c0 + kWmma < cEnd) prefetch(c0 + kWmma);

#pragma unroll
    for (int t = 0; t < kWin3Taps; ++t) {
      const int tr = t / 3, tc = t % 3;
      half16 aFrag[WM];
#pragma unroll
      for (int i = 0; i < WM; ++i)
        aFrag[i] = loadWmmaFrag(
            &As[(waveM * WM + i) * kWmma + lane16][t * kWmma], pair);
#pragma unroll
      for (int j = 0; j < WN; ++j) {
        const int n = waveN * WN * kWmma + j * kWmma + lane16;
        const int img = n / kTile, q = n % kTile;
        const half16 bFrag =
            loadWmmaFrag(&win[img][q / TW + tr][q % TW + tc][0], pair);
#pragma unroll
        for (int i = 0; i < WM; ++i)
          acc[i][j] = HIPDNN_WMMA_F32_16X16X16_F16(aFrag[i], bFrag, acc[i][j]);
      }
    }
  }

  float *wsb = SPLIT ? ws + static_cast<int64_t>(blockIdx.y) * pr.N *
                                pr.Cout * pr.Nout
                     : nullptr;
#pragma unroll
  for (int j = 0; j < WN; ++j) {
    const int n = waveN * WN * kWmma + j * kWmma + lane16;
    const int img = n / kTile, q = n % kTile;
    const int32_t oh = oh0 + q / TW, ow = ow0 + q % TW;
    const int64_t nb = n0 + img;
    if (nb >= pr.N || oh >= H || ow >= W) continue;
    const int64_t o = static_cast<int64_t>(oh) * pr.out1 + ow;
#pragma unroll
    for (int i = 0; i < WM; ++i)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int64_t m =
            m0 + (waveM * WM + i) * kWmma + hipdnn_wmma_acc_row(pair, e);
        if (m >= pr.MPerGroup) continue;
        const int64_t at = (nb * pr.Cout + m) * pr.Nout + o;
        if constexpr (SPLIT) {
          wsb[at] = acc[i][j][e];
        } else {
          const float bv = bias ? to_float<__half>(bias[m]) : 0.0f;
          y[at] = from_float<__half>(acc[i][j][e] + bv);
        }
      }
  }
}

// ---------------------------------------------------------------------------
// 1x1 convolution as a GEMM (fp16)
// ---------------------------------------------------------------------------
//
// A unit-stride, unpadded 1x1 convolution in NCHW is, per image, the matrix
// product Y[M = Cout][N = H*W] = W[M][K = Cin] * X[K][N]; X is already the B
// matrix, so there is no im2col to build and a GEMM-style kernel fits: a 64x64
// output tile, four waves of 2x2 WMMA fragments, K walked 64 taps at a time
// (one barrier per step), and the next step's global loads in flight in
// registers while the matrix cores work on this one, then written to the other
// half of a double-buffered LDS tile.
//
// A is [M][K] with K contiguous, which is the layout a fragment wants, so it is
// copied as 16-byte vectors. B is [K][N] with N contiguous, and a fragment
// wants K contiguous for one column, so B is transposed on the way in: each
// thread loads VECB adjacent columns from two consecutive K rows and packs the
// pairs (k, k+1) into one 32-bit LDS word per column. VECB is 8, 4 or 1 as the
// row length N is a multiple of 8, 4 or neither. Rows past M, columns past N
// and taps past K are zero-filled.
template <int BM, int BN, int BK, int WAVES_M, int WAVES_N, int VECB>
__global__ __launch_bounds__(WAVES_M *WAVES_N * 32) void conv1x1_wmma_kernel(
    const __half *__restrict__ x, const __half *__restrict__ w,
    const __half *__restrict__ bias, __half *__restrict__ y, ConvParams pr) {
  constexpr int kThreads = WAVES_M * WAVES_N * 32;
  constexpr int WM = BM / (WAVES_M * kWmma);
  constexpr int WN = BN / (WAVES_N * kWmma);
  // Row pitch in halves: 16-byte aligned for the fragment reads, and off the
  // LDS bank period so the lanes of a fragment read land on distinct banks.
  constexpr int LDK = BK + 8;
  constexpr int kVecA = 8; // halves per 16-byte load of A
  constexpr int kALoads = BM * BK / kVecA / kThreads;
  constexpr int kBItems = (BK / 2) * (BN / VECB) / kThreads;
  static_assert(BM * BK / kVecA % kThreads == 0, "A tiling");
  static_assert((BK / 2) * (BN / VECB) % kThreads == 0, "B tiling");
  static_assert(BK % kWmma == 0, "BK is a whole number of WMMA steps");

  __shared__ __align__(16) _Float16 As[2][BM * LDK];
  __shared__ __align__(16) _Float16 Bs[2][BN * LDK];

  const int tid = threadIdx.x;
  const int wave = tid / 32;
  const int lane16 = tid % kWmma;
  const int pair = (tid % 32) / kWmma;
  const int waveM = wave / WAVES_N;
  const int waveN = wave % WAVES_N;

  const int64_t n0 = static_cast<int64_t>(blockIdx.x) * BN;
  const int64_t m0 = static_cast<int64_t>(blockIdx.y) * BM;
  int64_t nbatch, g;
  blockBases(pr, blockIdx.z, nbatch, g);
  const int64_t K = pr.CinPerGroup, M = pr.MPerGroup, N = pr.Nout;
  const _Float16 *xb = reinterpret_cast<const _Float16 *>(x) +
                       (nbatch * pr.Cin + g * K) * pr.inPlane;
  const _Float16 *wb = reinterpret_cast<const _Float16 *>(w) + g * M * K;

  typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
  typedef unsigned int u32x2 __attribute__((ext_vector_type(2)));
  u32x4 aReg[kALoads];
  u32x4 bRegLo[kBItems], bRegHi[kBItems]; // two consecutive K rows of B

  const int aKv = (tid % (BK / kVecA)) * kVecA;
  const int aRow0 = tid / (BK / kVecA);
  constexpr int aRowStep = kThreads / (BK / kVecA);
  const int bNv = tid % (BN / VECB);
  const int bKp0 = tid / (BN / VECB);
  constexpr int bKpStep = kThreads / (BN / VECB);

  const auto loadChunk = [&](int64_t kBase) {
#pragma unroll
    for (int i = 0; i < kALoads; ++i) {
      const int64_t row = m0 + aRow0 + i * aRowStep;
      const int64_t k = kBase + aKv;
      u32x4 v = {0u, 0u, 0u, 0u};
      if (row < M && k < K)
        v = *reinterpret_cast<const u32x4 *>(wb + row * K + k);
      aReg[i] = v;
    }
#pragma unroll
    for (int i = 0; i < kBItems; ++i) {
      const int64_t k = kBase + 2 * (bKp0 + i * bKpStep);
      const int64_t n = n0 + bNv * VECB;
      u32x4 v0 = {0u, 0u, 0u, 0u}, v1 = {0u, 0u, 0u, 0u};
      if (n < N) {
        const _Float16 *p0 = xb + k * pr.inPlane + n;
        const _Float16 *p1 = p0 + pr.inPlane;
        if constexpr (VECB == 8) {
          if (k < K) v0 = *reinterpret_cast<const u32x4 *>(p0);
          if (k + 1 < K) v1 = *reinterpret_cast<const u32x4 *>(p1);
        } else if constexpr (VECB == 4) {
          if (k < K) {
            const u32x2 t = *reinterpret_cast<const u32x2 *>(p0);
            v0[0] = t[0];
            v0[1] = t[1];
          }
          if (k + 1 < K) {
            const u32x2 t = *reinterpret_cast<const u32x2 *>(p1);
            v1[0] = t[0];
            v1[1] = t[1];
          }
        } else {
          if (k < K) v0[0] = *reinterpret_cast<const unsigned short *>(p0);
          if (k + 1 < K) v1[0] = *reinterpret_cast<const unsigned short *>(p1);
        }
      }
      bRegLo[i] = v0;
      bRegHi[i] = v1;
    }
  };
  const auto storeChunk = [&](int buf) {
#pragma unroll
    for (int i = 0; i < kALoads; ++i)
      *reinterpret_cast<u32x4 *>(
          &As[buf][(aRow0 + i * aRowStep) * LDK + aKv]) = aReg[i];
#pragma unroll
    for (int i = 0; i < kBItems; ++i) {
      const int kp = bKp0 + i * bKpStep;
#pragma unroll
      for (int j = 0; j < VECB; ++j) {
        // Column j of the vector is half j % 2 of word j / 2 in each row.
        const unsigned lo = (bRegLo[i][j >> 1] >> ((j & 1) * 16)) & 0xffffu;
        const unsigned hi = (bRegHi[i][j >> 1] >> ((j & 1) * 16)) & 0xffffu;
        *reinterpret_cast<unsigned *>(
            &Bs[buf][(bNv * VECB + j) * LDK + 2 * kp]) = lo | (hi << 16);
      }
    }
  };

  float8 acc[WM][WN];
#pragma unroll
  for (int i = 0; i < WM; ++i)
#pragma unroll
    for (int j = 0; j < WN; ++j) acc[i][j] = (float8)0.0f;

  const int64_t nChunks = (K + BK - 1) / BK;
  loadChunk(0);
  storeChunk(0);
  __syncthreads();

  for (int64_t c = 0; c < nChunks; ++c) {
    const int buf = static_cast<int>(c & 1);
    if (c + 1 < nChunks) loadChunk((c + 1) * BK);
#pragma unroll
    for (int ks = 0; ks < BK / kWmma; ++ks) {
      half16 aFrag[WM], bFrag[WN];
#pragma unroll
      for (int i = 0; i < WM; ++i)
        aFrag[i] = loadWmmaFrag(
            &As[buf][(waveM * WM * kWmma + i * kWmma + lane16) * LDK +
                     ks * kWmma],
            pair);
#pragma unroll
      for (int j = 0; j < WN; ++j)
        bFrag[j] = loadWmmaFrag(
            &Bs[buf][(waveN * WN * kWmma + j * kWmma + lane16) * LDK +
                     ks * kWmma],
            pair);
#pragma unroll
      for (int i = 0; i < WM; ++i)
#pragma unroll
        for (int j = 0; j < WN; ++j)
          acc[i][j] =
              HIPDNN_WMMA_F32_16X16X16_F16(aFrag[i], bFrag[j], acc[i][j]);
    }
    // The next chunk goes to the half nobody is reading; one barrier both
    // publishes it and retires this chunk's reads.
    if (c + 1 < nChunks) storeChunk(buf ^ 1);
    __syncthreads();
  }

  const int64_t yBase = (nbatch * pr.Cout + g * M) * N;
#pragma unroll
  for (int i = 0; i < WM; ++i) {
#pragma unroll
    for (int j = 0; j < WN; ++j) {
      const int64_t o = n0 + waveN * WN * kWmma + j * kWmma + lane16;
      if (o >= N) continue;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int64_t m = m0 + waveM * WM * kWmma + i * kWmma +
                          hipdnn_wmma_acc_row(pair, e);
        if (m >= M) continue;
        const float bv = bias ? to_float<__half>(bias[g * M + m]) : 0.0f;
        y[yBase + m * N + o] = from_float<__half>(acc[i][j][e] + bv);
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Direct kernel — one thread per output element
// ---------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ void
conv_direct_device(const T *__restrict__ x, const T *__restrict__ w,
                   const T *__restrict__ bias, T *__restrict__ y,
                   const ConvParams &pr, int64_t total) {
  int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;

  // tid indexes Y as [N][Cout][Nout], row-major.
  const int64_t o = tid % pr.Nout;
  const int64_t rest = tid / pr.Nout;
  const int64_t oc = rest % pr.Cout;
  const int64_t nbatch = rest / pr.Cout;
  const int64_t g = oc / pr.MPerGroup;

  const PosOrigin org = decodeOrigin(pr, o);
  const T *wRow = w + oc * pr.K;
  const T *xChan = x + (nbatch * pr.Cin + g * pr.CinPerGroup) * pr.inPlane;

  float sum = bias ? to_float<T>(bias[oc]) : 0.0f;
  for (int64_t kidx = 0; kidx < pr.K; ++kidx)
    sum += to_float<T>(wRow[kidx]) * gatherB<T>(xChan, pr, org, kidx);
  y[tid] = from_float<T>(sum);
}

#if !defined(HIP_EP_DEVICE_ONLY)
template <typename T>
__global__ void conv_direct_kernel(const T *__restrict__ x,
                                   const T *__restrict__ w,
                                   const T *__restrict__ bias,
                                   T *__restrict__ y, ConvParams pr,
                                   int64_t total) {
  conv_direct_device<T>(x, w, bias, y, pr, total);
}
#endif // !defined(HIP_EP_DEVICE_ONLY)

// ---------------------------------------------------------------------------
// Depthwise kernel — one input channel per output channel
// ---------------------------------------------------------------------------
//
// group == C, so every group contracts over a single input channel and the
// implicit GEMM degenerates to M = 1: one filter row, kvol taps long. The tiled
// ladder cannot take it -- its narrowest row block is 32 -- so before this
// existed the depthwise shapes fell all the way through to conv_direct, and
// that is a bad fit for a reason that has nothing to do with tiling.
//
// conv_direct holds one output element per thread and decodes the contraction
// index on the spot, because in the general case every thread has a different
// output position and there is nothing to share a decode with. Depthwise breaks
// that assumption: the contraction *is* the kernel window, so all kvol slices
// are the same for every thread in the block, and decoding them per thread per
// tap means three reciprocal divisions and two 64-bit multiplies for each of
// the 49 taps of a 7x7 -- an index decode bill three times the size of the
// loads it is addressing. convnext is 36 such convs (7x7, stride 1, pad 3, at
// 96/192/384/768 channels and batch 32), which comes to ~885M decoded gathers
// per inference.
//
// So the block stages the whole contraction once: kvol KSlices and kvol filter
// taps into LDS, after which the inner loop is an LDS read, a bounds test, a
// gather and an FMA. Parallelism comes from (batch, channel), which is 3072 to
// 24576 blocks on convnext before the spatial split, so nothing is lost by
// giving each block a single channel.
//
// Threads are strided across output positions rather than given contiguous
// runs, so that for a fixed tap the lanes of a wave read consecutive input
// addresses and coalesce.

// Cap on the staged contraction. 7x7 is 49 and 11x11 is 121; anything larger
// keeps the old path rather than growing LDS for a shape no model asks for.
constexpr int kMaxDepthwiseK = 128;

template <typename T, int kThreads, int TN>
__device__ __forceinline__ void
conv_depthwise_device(const T *__restrict__ x, const T *__restrict__ w,
                      const T *__restrict__ bias, T *__restrict__ y,
                      const ConvParams &pr) {
  __shared__ KSlice ks[kMaxDepthwiseK];
  __shared__ float wf[kMaxDepthwiseK];

  const int tid = threadIdx.x;
  const int kvol = static_cast<int>(pr.kvol);

  // z indexes (batch, channel). group == Cout == Cin here, so the group index
  // is the channel index on both sides.
  const int64_t z = blockIdx.z;
  const int64_t nbatch = z / pr.group;
  const int64_t oc = z - nbatch * pr.group;

  for (int t = tid; t < kvol; t += kThreads) {
    ks[t] = makeKSlice(pr, t);
    wf[t] = to_float<T>(w[oc * pr.K + t]);
  }
  __syncthreads();

  const T *xChan = x + (nbatch * pr.Cin + oc) * pr.inPlane;
  T *yChan = y + (nbatch * pr.Cout + oc) * pr.Nout;
  const float bv = bias ? to_float<T>(bias[oc]) : 0.0f;

  const int64_t oBase =
      static_cast<int64_t>(blockIdx.x) * (kThreads * TN) + tid;

  PosOrigin org[TN];
  float acc[TN];
  bool live[TN];
#pragma unroll
  for (int j = 0; j < TN; ++j) {
    const int64_t o = oBase + static_cast<int64_t>(j) * kThreads;
    live[j] = o < pr.Nout;
    org[j] = live[j] ? decodeOrigin(pr, o) : PosOrigin{0, 0, 0, 0};
    acc[j] = bv;
  }

  for (int k = 0; k < kvol; ++k) {
    const KSlice s = ks[k];
    const float wv = wf[k];
#pragma unroll
    for (int j = 0; j < TN; ++j)
      if (live[j]) acc[j] += wv * gatherSplit<T>(xChan, pr, org[j], s);
  }

#pragma unroll
  for (int j = 0; j < TN; ++j) {
    const int64_t o = oBase + static_cast<int64_t>(j) * kThreads;
    if (live[j]) yChan[o] = from_float<T>(acc[j]);
  }
}

#if defined(HIP_EP_DEVICE_ONLY)
__device__ __forceinline__ ConvParams makeDeviceConvParams(
    int64_t N, int64_t Cin, int64_t Cout, int64_t group, int64_t in0,
    int64_t in1, int64_t in2, int64_t out0, int64_t out1, int64_t out2,
    int64_t k0, int64_t k1, int64_t k2, int64_t s0, int64_t s1, int64_t s2,
    int64_t p0, int64_t p1, int64_t p2, int64_t d0, int64_t d1, int64_t d2,
    uint32_t rKvol_mul, uint32_t rKvol_shr, uint32_t rK1k2_mul,
    uint32_t rK1k2_shr, uint32_t rK2_mul, uint32_t rK2_shr,
    uint32_t rOut1out2_mul, uint32_t rOut1out2_shr, uint32_t rOut2_mul,
    uint32_t rOut2_shr) {
  ConvParams pr{};
  pr.N = N;
  pr.Cin = Cin;
  pr.Cout = Cout;
  pr.group = group;
  pr.CinPerGroup = Cin / group;
  pr.MPerGroup = Cout / group;
  pr.in0 = in0; pr.in1 = in1; pr.in2 = in2;
  pr.in0i = static_cast<int32_t>(in0);
  pr.in1i = static_cast<int32_t>(in1);
  pr.in2i = static_cast<int32_t>(in2);
  pr.out0 = out0; pr.out1 = out1; pr.out2 = out2;
  pr.k0 = k0; pr.k1 = k1; pr.k2 = k2;
  pr.s0 = s0; pr.s1 = s1; pr.s2 = s2;
  pr.p0 = p0; pr.p1 = p1; pr.p2 = p2;
  pr.d0 = d0; pr.d1 = d1; pr.d2 = d2;
  pr.kvol = k0 * k1 * k2;
  pr.K = pr.CinPerGroup * pr.kvol;
  pr.Nout = out0 * out1 * out2;
  pr.inPlane = in0 * in1 * in2;
  pr.k1k2 = k1 * k2;
  pr.out1out2 = out1 * out2;
  pr.rKvol = {rKvol_mul, rKvol_shr};
  pr.rK1k2 = {rK1k2_mul, rK1k2_shr};
  pr.rK2 = {rK2_mul, rK2_shr};
  pr.rOut1out2 = {rOut1out2_mul, rOut1out2_shr};
  pr.rOut2 = {rOut2_mul, rOut2_shr};
  return pr;
}

__device__ __forceinline__ void conv_i32_nchw_device(
    const int32_t *__restrict__ input, const int32_t *__restrict__ weight,
    const int32_t *__restrict__ bias, int32_t *__restrict__ output, int64_t N,
    int64_t Cin, int64_t Cout, int64_t H, int64_t W, int64_t OH, int64_t OW,
    int64_t KH, int64_t KW, int64_t SH, int64_t SW, int64_t PH, int64_t PW,
    int64_t DH, int64_t DW, int64_t group) {
  const int64_t total = N * Cout * OH * OW;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  const int64_t coutPerGroup = Cout / group;
  const int64_t cinPerGroup = Cin / group;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    int64_t ow = idx % OW;
    int64_t tmp = idx / OW;
    int64_t oh = tmp % OH;
    tmp /= OH;
    int64_t oc = tmp % Cout;
    int64_t n = tmp / Cout;
    int64_t g = oc / coutPerGroup;
    int64_t icBase = g * cinPerGroup;
    int64_t acc = 0;
    for (int64_t ic = 0; ic < cinPerGroup; ++ic) {
      for (int64_t kh = 0; kh < KH; ++kh) {
        int64_t ih = oh * SH - PH + kh * DH;
        if (ih < 0 || ih >= H)
          continue;
        for (int64_t kw = 0; kw < KW; ++kw) {
          int64_t iw = ow * SW - PW + kw * DW;
          if (iw < 0 || iw >= W)
            continue;
          int64_t inOff = ((n * Cin + (icBase + ic)) * H + ih) * W + iw;
          int64_t wOff = ((oc * cinPerGroup + ic) * KH + kh) * KW + kw;
          acc += static_cast<int64_t>(input[inOff]) *
                 static_cast<int64_t>(weight[wOff]);
        }
      }
    }
    if (bias)
      acc += bias[oc];
    output[((n * Cout + oc) * OH + oh) * OW + ow] = static_cast<int32_t>(acc);
  }
}
} // namespace

#define HIPEP_CONV_SCALAR_PARAMS                                               \
  int64_t N, int64_t Cin, int64_t Cout, int64_t group, int64_t in0,            \
      int64_t in1, int64_t in2, int64_t out0, int64_t out1, int64_t out2,      \
      int64_t k0, int64_t k1, int64_t k2, int64_t s0, int64_t s1, int64_t s2,  \
      int64_t p0, int64_t p1, int64_t p2, int64_t d0, int64_t d1, int64_t d2,  \
      uint32_t rKvol_mul, uint32_t rKvol_shr, uint32_t rK1k2_mul,              \
      uint32_t rK1k2_shr, uint32_t rK2_mul, uint32_t rK2_shr,                  \
      uint32_t rOut1out2_mul, uint32_t rOut1out2_shr, uint32_t rOut2_mul,      \
      uint32_t rOut2_shr

#define HIPEP_CONV_SCALAR_ARGS                                                 \
  N, Cin, Cout, group, in0, in1, in2, out0, out1, out2, k0, k1, k2, s0, s1,    \
      s2, p0, p1, p2, d0, d1, d2, rKvol_mul, rKvol_shr, rK1k2_mul, rK1k2_shr,  \
      rK2_mul, rK2_shr, rOut1out2_mul, rOut1out2_shr, rOut2_mul, rOut2_shr

#define HIPEP_NATIVE_CONV_DW(dsuf, T, TPB, TN)                                 \
  extern "C" __global__ __launch_bounds__(TPB) void                            \
  hipep_native_conv_depthwise_b##TPB##_t##TN##_##dsuf(                         \
      const T *__restrict__ x, const T *__restrict__ w, T *__restrict__ y,     \
      HIPEP_CONV_SCALAR_PARAMS) {                                              \
    ConvParams pr = makeDeviceConvParams(HIPEP_CONV_SCALAR_ARGS);              \
    conv_depthwise_device<T, TPB, TN>(x, w, nullptr, y, pr);                   \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(TPB) void                            \
  hipep_native_conv_depthwise_bias_b##TPB##_t##TN##_##dsuf(                    \
      const T *__restrict__ x, const T *__restrict__ w,                        \
      const T *__restrict__ bias, T *__restrict__ y,                           \
      HIPEP_CONV_SCALAR_PARAMS) {                                              \
    ConvParams pr = makeDeviceConvParams(HIPEP_CONV_SCALAR_ARGS);              \
    conv_depthwise_device<T, TPB, TN>(x, w, bias, y, pr);                      \
  }

#define HIPEP_NATIVE_CONV_DTYPE(dsuf, T)                                       \
  extern "C" __global__ __launch_bounds__(256) void                            \
  hipep_native_conv_direct_##dsuf(                                             \
      const T *__restrict__ x, const T *__restrict__ w, T *__restrict__ y,     \
      HIPEP_CONV_SCALAR_PARAMS) {                                              \
    ConvParams pr = makeDeviceConvParams(HIPEP_CONV_SCALAR_ARGS);              \
    conv_direct_device<T>(x, w, nullptr, y, pr, pr.N * pr.Cout * pr.Nout);     \
  }                                                                            \
  extern "C" __global__ __launch_bounds__(256) void                            \
  hipep_native_conv_direct_bias_##dsuf(                                        \
      const T *__restrict__ x, const T *__restrict__ w,                        \
      const T *__restrict__ bias, T *__restrict__ y,                           \
      HIPEP_CONV_SCALAR_PARAMS) {                                              \
    ConvParams pr = makeDeviceConvParams(HIPEP_CONV_SCALAR_ARGS);              \
    conv_direct_device<T>(x, w, bias, y, pr, pr.N * pr.Cout * pr.Nout);        \
  }                                                                            \
  HIPEP_NATIVE_CONV_DW(dsuf, T, 64, 1)                                         \
  HIPEP_NATIVE_CONV_DW(dsuf, T, 256, 1)                                        \
  HIPEP_NATIVE_CONV_DW(dsuf, T, 256, 4)

HIPEP_NATIVE_CONV_DTYPE(f16, __half)
HIPEP_NATIVE_CONV_DTYPE(bf16, hip_bfloat16)
HIPEP_NATIVE_CONV_DTYPE(f32, float)

extern "C" __global__ __launch_bounds__(256) void hipep_native_conv_i32_nchw(
    const int32_t *__restrict__ input, const int32_t *__restrict__ weight,
    int32_t *__restrict__ output, int64_t N, int64_t Cin, int64_t Cout,
    int64_t H, int64_t W, int64_t OH, int64_t OW, int64_t KH, int64_t KW,
    int64_t SH, int64_t SW, int64_t PH, int64_t PW, int64_t DH, int64_t DW,
    int64_t group) {
  conv_i32_nchw_device(input, weight, nullptr, output, N, Cin, Cout, H, W, OH,
                       OW, KH, KW, SH, SW, PH, PW, DH, DW, group);
}

extern "C" __global__ __launch_bounds__(256) void
hipep_native_conv_i32_nchw_bias(
    const int32_t *__restrict__ input, const int32_t *__restrict__ weight,
    const int32_t *__restrict__ bias, int32_t *__restrict__ output, int64_t N,
    int64_t Cin, int64_t Cout, int64_t H, int64_t W, int64_t OH, int64_t OW,
    int64_t KH, int64_t KW, int64_t SH, int64_t SW, int64_t PH, int64_t PW,
    int64_t DH, int64_t DW, int64_t group) {
  conv_i32_nchw_device(input, weight, bias, output, N, Cin, Cout, H, W, OH, OW,
                       KH, KW, SH, SW, PH, PW, DH, DW, group);
}

#undef HIPEP_NATIVE_CONV_DTYPE
#undef HIPEP_NATIVE_CONV_DW
#undef HIPEP_CONV_SCALAR_ARGS
#undef HIPEP_CONV_SCALAR_PARAMS

#else // !defined(HIP_EP_DEVICE_ONLY)

template <typename T, int kThreads, int TN>
__global__ __launch_bounds__(kThreads) void
conv_depthwise_kernel(const T *__restrict__ x, const T *__restrict__ w,
                      const T *__restrict__ bias, T *__restrict__ y,
                      ConvParams pr) {
  conv_depthwise_device<T, kThreads, TN>(x, w, bias, y, pr);
}

template <typename T, int kThreads, int TN>
static void launchDepthwise(hipStream_t stream, const void *x, const void *w,
                            const void *bias, void *y, const ConvParams &pr) {
  const int64_t perBlock = kThreads * TN;
  dim3 grid(static_cast<unsigned>((pr.Nout + perBlock - 1) / perBlock), 1u,
            static_cast<unsigned>(pr.N * pr.group));
  hipLaunchKernelGGL((conv_depthwise_kernel<T, kThreads, TN>), grid,
                     dim3(kThreads), 0, stream, static_cast<const T *>(x),
                     static_cast<const T *>(w), static_cast<const T *>(bias),
                     static_cast<T *>(y), pr);
}

// True depthwise: one input channel and one output channel per group. The
// channel-multiplier case (MPerGroup > 1) still has a real contraction per
// output row and is left to the ladder.
static bool isDepthwise(const ConvParams &pr) {
  return pr.CinPerGroup == 1 && pr.MPerGroup == 1 &&
         pr.kvol <= kMaxDepthwiseK && pr.group > 1;
}

template <typename T>
static void launchDepthwiseForShape(hipStream_t stream, const void *x,
                                    const void *w, const void *bias, void *y,
                                    const ConvParams &pr) {
  // Pick the block so that a block covers roughly one channel's output plane:
  // the grid is already (batch x channels) deep, so a block that overshoots the
  // plane only costs idle lanes. convnext's four sizes are 3136, 784, 196 and
  // 49 positions.
  if (pr.Nout <= 64)
    launchDepthwise<T, 64, 1>(stream, x, w, bias, y, pr);
  else if (pr.Nout <= 512)
    launchDepthwise<T, 256, 1>(stream, x, w, bias, y, pr);
  else
    launchDepthwise<T, 256, 4>(stream, x, w, bias, y, pr);
}

// ---------------------------------------------------------------------------
// Launch
// ---------------------------------------------------------------------------

// Per-device host caches below hold this many device ordinals; a higher one is
// queried on every call.
constexpr int kMaxCachedDevices = 16;

// Compute units the driver reports. On RDNA this counts WGPs rather than CUs (a
// 40-CU 8060S reports 20), so it is only ever usable as a relative "how wide is
// this part" figure -- never to derive an absolute CU count. Cached per device
// ordinal; a failed query is not cached, and clears the error it left so the
// check after the launch does not report it.
static int deviceUnitCount() {
  static int cached[kMaxCachedDevices] = {}; // 0 == not queried yet
  int dev = 0;
  hipDeviceProp_t prop{};
  if (hipGetDevice(&dev) != hipSuccess || dev < 0) {
    (void)hipGetLastError();
    return 16; // assume a small part rather than over-tiling a big one
  }
  if (dev < kMaxCachedDevices && cached[dev] > 0) return cached[dev];
  if (hipGetDeviceProperties(&prop, dev) != hipSuccess ||
      prop.multiProcessorCount <= 0) {
    (void)hipGetLastError();
    return 16;
  }
  if (dev < kMaxCachedDevices) cached[dev] = prop.multiProcessorCount;
  return prop.multiProcessorCount;
}

constexpr int kBK = 16;

// Which kernel a shape landed on. Only the pick, so that a model run under
// HIPDNN_EP_DEBUG can be tallied by kernel without re-deriving the ladder.
// `detail` names the instance after the pick and its space, so a tally by
// pick= still counts every instance of a kernel together.
static inline void logPick(const char *what, const ConvParams &pr,
                           const char *detail = "") {
  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_conv pick=%s%s Cin/g=%lld M/g=%lld "
      "out=[%lld,%lld] k=[%lld,%lld] s=[%lld,%lld]\n",
      what, detail, (long long)pr.CinPerGroup, (long long)pr.MPerGroup,
      (long long)pr.out0, (long long)pr.out1, (long long)pr.k0,
      (long long)pr.k1, (long long)pr.s0, (long long)pr.s1);
}

// Split-K limits shared by the scalar and the WMMA kernels: the fewest taps a
// slice may have, and the largest workspace a split may ask for. Both were tuned
// on one 40-CU gfx1151 only, and the cap is a footprint limit rather than a
// tuned value. docs/design/conv-split-k.md has the measurements behind them.
//
// TODO: re-derive both per architecture (other gfx11.5 parts, gfx12, CDNA)
// before relying on them elsewhere; see "Constants" in that document.
constexpr int64_t kSplitMinTaps = 256;
constexpr int64_t kSplitMaxWorkspace = 32ll << 20;

// Splits a reduction of `total` units across blocks. It starts from enough
// slices to take a grid of `blocks` up to `target`, caps the count so a slice
// keeps at least `minLen` units and the partial sums (`bytesPerSlice` each) fit
// in kSplitMaxWorkspace, then rounds the slice length up to a multiple of
// `granule` and recomputes the count that length implies. split == 1 means the
// reduction is not worth cutting.
struct SliceSplit {
  int split;
  int64_t chunk;
};

static SliceSplit sliceSplit(int64_t blocks, int64_t total, int64_t granule,
                             int64_t minLen, int64_t target,
                             int64_t bytesPerSlice) {
  int64_t s = (target + blocks - 1) / blocks;
  const int64_t maxSplit = total / minLen > 1 ? total / minLen : 1;
  if (s > maxSplit) s = maxSplit;
  while (s > 1 && s * bytesPerSlice > kSplitMaxWorkspace) --s;
  int64_t chunk = (total + s - 1) / s;
  chunk = (chunk + granule - 1) / granule * granule;
  s = (total + chunk - 1) / chunk;
  return {static_cast<int>(s), chunk};
}

// Source of the partial-sum workspace: the caller's allocation callback, or
// nothing, in which case split-K is simply not used.
struct WorkspaceSource {
  hip_conv_workspace_fn fn;
  void *ctx;
  float *get(size_t bytes) const {
    return fn ? static_cast<float *>(fn(ctx, bytes)) : nullptr;
  }
};

// y = bias + sum over the split-K slices, one thread per output element so the
// reads and the write are coalesced. The slices are added in index order, so the
// result does not depend on which block finished first.
template <typename T>
__global__ void conv_splitk_reduce_kernel(const float *__restrict__ ws,
                                          const T *__restrict__ bias,
                                          T *__restrict__ y, int64_t total,
                                          int split, int64_t Cout,
                                          int64_t Nout) {
  const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  float acc = 0.0f;
  for (int s = 0; s < split; ++s) acc += ws[s * total + i];
  if (bias) acc += to_float<T>(bias[(i / Nout) % Cout]);
  y[i] = from_float<T>(acc);
}

// Launches one scalar tile. With split > 1 the reduction is cut across
// blockIdx.y into slices of `chunk` taps whose partial sums go to `ws`, and a
// reduce kernel finishes the job.
template <typename T, int BM, int BN, int TM, int TN>
static void launchTile(hipStream_t stream, const void *x, const void *w,
                       const void *bias, void *y, const ConvParams &base,
                       int split = 0, int64_t chunk = 0, float *ws = nullptr) {
  ConvParams pr = withTileGrid(base, BM, BN);
  pr.kSplit = split;
  pr.kChunk = chunk;
  logPick(split > 1 ? "tiled+splitk" : "tiled", pr);
  dim3 grid(swizzledGridX(pr), split > 1 ? static_cast<unsigned>(split) : 1u,
            static_cast<unsigned>(pr.N * pr.group));
  hipLaunchKernelGGL((conv_tiled_kernel<T, BM, BN, kBK, TM, TN>), grid,
                     dim3((BM / TM) * (BN / TN)), 0, stream,
                     static_cast<const T *>(x), static_cast<const T *>(w),
                     static_cast<const T *>(bias), static_cast<T *>(y), ws, pr);
  if (split > 1) {
    const int64_t total = pr.N * pr.Cout * pr.Nout;
    hipLaunchKernelGGL(conv_splitk_reduce_kernel<T>,
                       dim3(static_cast<unsigned>((total + 255) / 256)),
                       dim3(256), 0, stream, ws, static_cast<const T *>(bias),
                       static_cast<T *>(y), total, split, pr.Cout, pr.Nout);
  }
}

// What the fp16 launchers need to decide on a split: the workspace source and
// the device's CU count.
struct SplitEnv {
  WorkspaceSource wsrc;
  int64_t cus;
};

// Split-K for the WMMA kernels, applied to whatever tile the ladder chose. The
// reduction (`total` units: taps for conv_wmma_kernel, input channels for
// conv_window_kernel) is cut into `split` chunks of `chunk` units, a multiple of
// `granule` (the WMMA depth), when the tile's grid has at most one block per CU
// and the reduction is long enough that each chunk keeps at least `minLen`
// units.
// Not swept for fp16.
static bool planFp16Split(const ConvParams &pr, int64_t blocks, int64_t total,
                          int64_t granule, int64_t minLen, int64_t cus,
                          int &split, int64_t &chunk) {
  split = 1;
  chunk = 0;
  if (blocks > cus) return false;
  const SliceSplit sp = sliceSplit(blocks, total, granule, minLen, 2 * cus,
                                   pr.N * pr.Cout * pr.Nout * 4);
  if (sp.split <= 1) return false;
  split = sp.split;
  chunk = sp.chunk;
  return true;
}

// Adds the split-K slices (and the bias) into y, as for the scalar tiles. Not
// launched if the partial-sum kernel `what` failed to launch, since the slices
// would be stale. Errors are peeked, not cleared: launch() returns them.
static void launchFp16SplitReduce(hipStream_t stream, const char *what,
                                  const void *bias, void *y, float *ws,
                                  const ConvParams &pr, int split) {
  const hipError_t perr = hipPeekAtLastError();
  if (perr != hipSuccess) {
    fprintf(stderr,
            "[custom_kernels] hip_conv %s+splitk partial-sum launch failed, "
            "reduce not launched: %s\n",
            what, hipGetErrorString(perr));
    return;
  }
  const int64_t total = pr.N * pr.Cout * pr.Nout;
  hipLaunchKernelGGL(conv_splitk_reduce_kernel<__half>,
                     dim3(static_cast<unsigned>((total + 255) / 256)),
                     dim3(256), 0, stream, ws,
                     static_cast<const __half *>(bias), static_cast<__half *>(y),
                     total, split, pr.Cout, pr.Nout);
  const hipError_t rerr = hipPeekAtLastError();
  if (rerr != hipSuccess)
    fprintf(stderr,
            "[custom_kernels] hip_conv %s+splitk reduce launch failed: %s\n",
            what, hipGetErrorString(rerr));
}

template <int BM, int BN, int WM, int WN>
static void launchWmma(hipStream_t stream, const void *x, const void *w,
                       const void *bias, void *y, const ConvParams &base,
                       const SplitEnv &env) {
  constexpr int threads = (BM / (WM * kWmma)) * (BN / (WN * kWmma)) * 32;
  ConvParams pr = withTileGrid(base, BM, BN);
  int split = 1;
  int64_t chunk = 0;
  float *ws = nullptr;
  const int64_t blocks =
      static_cast<int64_t>(swizzledGridX(pr)) * pr.N * pr.group;
  if (planFp16Split(pr, blocks, pr.K, kWmma, kSplitMinTaps, env.cus, split,
                    chunk)) {
    ws = env.wsrc.get(static_cast<size_t>(split) * pr.N * pr.Cout * pr.Nout * 4);
    if (!ws) split = 1;
  }
  pr.kSplit = split;
  pr.kChunk = chunk;
  logPick(split > 1 ? "wmma+splitk" : "wmma", pr);
  dim3 grid(swizzledGridX(pr), split > 1 ? static_cast<unsigned>(split) : 1u,
            static_cast<unsigned>(pr.N * pr.group));
  // The vectorised stage needs a whole wave's worth of column groups, so it is
  // only instantiated for the tiles wide enough to supply them.
  constexpr bool kVecEligible =
      (BN % 8 == 0) && (((BN / 8) * kWmma) % threads == 0);
  if constexpr (kVecEligible) {
    if (pr.innerVec) {
      hipLaunchKernelGGL((conv_wmma_kernel<BM, BN, WM, WN, true>), grid,
                         dim3(threads), 0, stream,
                         static_cast<const __half *>(x),
                         static_cast<const __half *>(w),
                         static_cast<const __half *>(bias),
                         static_cast<__half *>(y), ws, pr);
      if (split > 1)
        launchFp16SplitReduce(stream, "wmma", bias, y, ws, pr, split);
      return;
    }
  }
  hipLaunchKernelGGL((conv_wmma_kernel<BM, BN, WM, WN, false>), grid,
                     dim3(threads), 0, stream, static_cast<const __half *>(x),
                     static_cast<const __half *>(w),
                     static_cast<const __half *>(bias),
                     static_cast<__half *>(y), ws, pr);
  if (split > 1)
    launchFp16SplitReduce(stream, "wmma", bias, y, ws, pr, split);
}

constexpr int kWinKMax = 3; // largest kernel extent the window kernel stages

// How many CUs one unit of deviceUnitCount() stands for. RDNA (wave32) reports
// WGPs, which are two CUs each, so a coverage test stated in units of real
// compute has to double it; CDNA (wave64) reports CUs already. Kept as a named
// function because the two ladders below disagree about whether they want WGPs
// or CUs and the difference is otherwise invisible at the call site.
static int cusPerUnit() { return hipdnn_device_is_wave64() ? 1 : 2; }

template <int BM, int TH, int TW, int WM, int WN>
static void launchWindow(hipStream_t stream, const void *x, const void *w,
                         const void *bias, void *y, const ConvParams &base,
                         const SplitEnv &env) {
  constexpr int threads =
      (BM / (WM * kWmma)) * ((TH * TW) / (WN * kWmma)) * 32;
  ConvParams pr = withWindowGrid(base, BM, TH, TW);
  int split = 1;
  int64_t chunk = 0;
  float *ws = nullptr;
  const int64_t blocks =
      static_cast<int64_t>(swizzledGridX(pr)) * pr.N * pr.group;
  // The window kernel's reduction is over input channels, 16 at a time; keep at
  // least two such slices (32 channels) in a chunk.
  if (planFp16Split(pr, blocks, pr.CinPerGroup, kWmma, 2 * kWmma, env.cus,
                    split, chunk)) {
    ws = env.wsrc.get(static_cast<size_t>(split) * pr.N * pr.Cout * pr.Nout * 4);
    if (!ws) split = 1;
  }
  pr.kSplit = split;
  pr.kChunk = chunk;
  logPick(split > 1 ? "window+splitk" : "window", pr);
  dim3 grid(swizzledGridX(pr), split > 1 ? static_cast<unsigned>(split) : 1u,
            static_cast<unsigned>(pr.N * pr.group));
  hipLaunchKernelGGL((conv_window_kernel<BM, TH, TW, WM, WN, kWinKMax>), grid,
                     dim3(threads), 0, stream,
                     static_cast<const __half *>(x),
                     static_cast<const __half *>(w),
                     static_cast<const __half *>(bias),
                     static_cast<__half *>(y), ws, pr);
  if (split > 1)
    launchFp16SplitReduce(stream, "window", bias, y, ws, pr, split);
}

// How many blocks of a window3x3 kernel one WGP holds at once, by its VGPRs
// (1024 per lane on the smallest gfx11 SIMD, four SIMDs) and its LDS (128 KB
// per WGP on gfx11); 0 if the attributes are unavailable, and then the grid
// runs unsplit. Parts with more VGPRs per SIMD hold more blocks than this, so
// there the split aims low.
// It counts at most eight waves per SIMD: more resident blocks than that do not
// pay for more slices.
// HIP's occupancy query charges one CU's LDS to a whole WGP on RDNA (see
// kv_pareto_k8v8.hip), so it is not used.
// The attributes can differ between devices, so `cached` (one array per kernel)
// holds the count plus one per device ordinal; a failed query is not cached.
static int window3x3BlocksPerWgp(const void *kernel, int threads,
                                 int (&cached)[kMaxCachedDevices]) {
  int dev = 0;
  hipFuncAttributes a{};
  // launch() reads hipGetLastError() after dispatch to judge the kernel, so a
  // failed query clears the error it left.
  if (hipGetDevice(&dev) != hipSuccess || dev < 0) {
    (void)hipGetLastError();
    return 0;
  }
  if (dev < kMaxCachedDevices && cached[dev] > 0) return cached[dev] - 1;
  if (hipFuncGetAttributes(&a, kernel) != hipSuccess || a.numRegs <= 0) {
    (void)hipGetLastError();
    return 0;
  }
  const int vgprs = (a.numRegs + 7) / 8 * 8;
  const int perSimd = 1024 / vgprs < 8 ? 1024 / vgprs : 8;
  const int byRegs = 4 * perSimd / (threads / 32);
  const int byLds = a.sharedSizeBytes > 0
                        ? static_cast<int>((128 << 10) / a.sharedSizeBytes)
                        : byRegs;
  const int perWgp = byRegs < byLds ? byRegs : byLds;
  if (dev < kMaxCachedDevices) cached[dev] = perWgp + 1;
  return perWgp;
}

// A 3x3 window grid of at most one block per CU cuts its input channels into
// slices, as planFp16Split does for the other WMMA kernels, but it aims for the
// blocks the device holds at once instead of two blocks per CU. The slices
// read disjoint parts of the filter, so the traffic stays the same and more
// blocks read it. A grid that already fills the blocks held at once runs
// unsplit, except without prefetch: there a block waits on every slice's
// loads, and from 256 input channels the grid still takes at least two
// slices. A slice keeps at least 32 input channels.
// docs/design/conv-split-k.md has the measurements.
constexpr int64_t kWin3MinSliceCin = 2 * kWmma;

template <int BM, int TH, int TW, int IMGS, int WM, int WN, bool PF>
static void launchWindow3x3(hipStream_t stream, const void *x, const void *w,
                            const void *bias, void *y, const ConvParams &base,
                            const SplitEnv &env) {
  constexpr int threads =
      (BM / (WM * kWmma)) * ((IMGS * TH * TW) / (WN * kWmma)) * 32;
  // The window kernels need WMMA, so the device is RDNA: two CUs per WGP.
  static int perWgpCache[kMaxCachedDevices] = {};
  const int perWgp = window3x3BlocksPerWgp(
      reinterpret_cast<const void *>(
          &conv_window3x3_kernel<BM, TH, TW, IMGS, WM, WN, PF, false>),
      threads, perWgpCache);
  ConvParams pr = withWindow3x3Grid(base, BM, TH, TW);
  const int64_t imgBlocks = (pr.N + IMGS - 1) / IMGS;
  const int64_t blocks = pr.nBlkM * pr.nBlkN * imgBlocks;
  const int64_t held = env.cus / 2 * perWgp;
  const int64_t sliceBytes = pr.N * pr.Cout * pr.Nout * 4;
  SliceSplit sp{1, 0};
  if (blocks <= env.cus && held > 0)
    sp = sliceSplit(blocks, pr.Cin, kWmma, kWin3MinSliceCin,
                    !PF && pr.Cin >= 256 && held < 2 * blocks ? 2 * blocks
                                                              : held,
                    sliceBytes);
  float *ws = sp.split > 1
                  ? env.wsrc.get(static_cast<size_t>(sp.split) * sliceBytes)
                  : nullptr;
  const int split = ws ? sp.split : 1;
  pr.kSplit = split;
  pr.kChunk = ws ? sp.chunk : 0;
  char inst[64] = "";
  if (custom_kernels_debug_enabled())
    snprintf(inst, sizeof(inst), " tile=%dx%dx%d imgs=%d wm=%d pf=%d", BM, TH,
             TW, IMGS, WM, PF ? 1 : 0);
  logPick(ws ? "window3x3+splitk" : "window3x3", pr, inst);
  const dim3 grid(static_cast<unsigned>(pr.nBlkM * pr.nBlkN),
                  static_cast<unsigned>(split),
                  static_cast<unsigned>(imgBlocks));
  const auto *xh = static_cast<const __half *>(x);
  const auto *wh = static_cast<const __half *>(w);
  const auto *bh = static_cast<const __half *>(bias);
  auto *yh = static_cast<__half *>(y);
  if (ws) {
    hipLaunchKernelGGL(
        (conv_window3x3_kernel<BM, TH, TW, IMGS, WM, WN, PF, true>), grid,
        dim3(threads), 0, stream, xh, wh, bh, yh, ws, pr);
    launchFp16SplitReduce(stream, "window3x3", bias, y, ws, pr, split);
  } else {
    hipLaunchKernelGGL(
        (conv_window3x3_kernel<BM, TH, TW, IMGS, WM, WN, PF, false>), grid,
        dim3(threads), 0, stream, xh, wh, bh, yh, ws, pr);
  }
}

template <int BM, int TH, int TW, int IMGS, int WN>
static void launchWindow3x3Tile(hipStream_t stream, const void *x,
                                const void *w, const void *bias, void *y,
                                const ConvParams &pr, const SplitEnv &env,
                                bool heavy) {
  if (heavy)
    launchWindow3x3<BM, TH, TW, IMGS, 1, WN, true>(stream, x, w, bias, y, pr,
                                                   env);
  else
    launchWindow3x3<BM, TH, TW, IMGS, 1, WN, false>(stream, x, w, bias, y, pr,
                                                    env);
}

// Whether conv_window3x3_kernel can run this shape: a 3x3 "same" convolution
// whose channel slices and window rows line up with its 16-byte loads. The
// Cin and MPerGroup floors are profitability bounds, not correctness ones.
static bool window3x3Eligible(const ConvParams &pr, const void *x,
                              const void *w) {
  const uintptr_t align = reinterpret_cast<uintptr_t>(x) |
                          reinterpret_cast<uintptr_t>(w);
  return pr.innerAxis == 1 && pr.group == 1 && pr.k0 == 3 && pr.k1 == 3 &&
         pr.k2 == 1 && pr.in2 == 1 && pr.out2 == 1 && pr.s0 == 1 &&
         pr.s1 == 1 &&
         pr.d0 == 1 && pr.d1 == 1 && pr.p0 == 1 && pr.p1 == 1 &&
         pr.out0 == pr.in0 && pr.out1 == pr.in1 && pr.in1 % 8 == 0 &&
         pr.Cin % kWmma == 0 && pr.Cin >= 128 && pr.MPerGroup >= 64 &&
         align % 16 == 0;
}

// Whether the window kernel can run this shape at all. Everything here is a
// correctness gate, not a profitability one: the window extent has to be a
// compile-time constant for it to be an LDS array, which pins stride, dilation
// and the largest kernel extent. Rank 2 takes the caller's rank as well as the
// third axis's extents: a rank-3 conv whose last axis has extent 1 can still
// stride or pad it.
static bool windowEligible(const ConvParams &pr) {
  return pr.innerAxis == 1 && pr.k2 == 1 && pr.in2 == 1 &&
         pr.out2 == 1 && // rank 2
         pr.s0 == 1 && pr.s1 == 1 && pr.d0 == 1 && pr.d1 == 1 &&
         pr.k0 >= 1 && pr.k0 <= kWinKMax && pr.k1 >= 1 && pr.k1 <= kWinKMax &&
         pr.kvol > 1; // a 1x1 has nothing to amortise and no halo to pay for
}

// How many blocks a window tile makes. Its column blocks tile the plane in two
// dimensions, so this is not tileCovers with bn = th*tw: a 16x16 tile of a
// 20x20 output covers it in 2x2 blocks, where 256 flattened positions would
// cover the same 400 in two.
static bool windowCovers(const ConvParams &pr, int64_t bm, int64_t th,
                         int64_t tw, int64_t units) {
  const int64_t blocks = ((pr.MPerGroup + bm - 1) / bm) *
                         ((pr.out0 + th - 1) / th) *
                         ((pr.out1 + tw - 1) / tw) * pr.N * pr.group;
  return blocks >= units;
}

// How many blocks a bm x bn tile makes for this convolution.
static int64_t tileBlocks(const ConvParams &pr, int64_t bm, int64_t bn) {
  return ((pr.MPerGroup + bm - 1) / bm) * ((pr.Nout + bn - 1) / bn) * pr.N *
         pr.group;
}

// Whether a tile shape is worth using: its row block has to be fully live (a
// block computes its whole tile whether or not the rows exist) and the grid it
// produces has to cover the device.
//
// `units` is whatever the caller decided a covered device is worth in blocks,
// and the two ladders disagree: the fp16 one asks for CUs, the scalar one for
// deviceUnitCount()'s WGPs, which is half as many. Neither is obviously right
// and both are calibrated rather than derived, so the unit is the caller's to
// choose and this only does the arithmetic.
static bool tileCovers(const ConvParams &pr, int64_t bm, int64_t bn,
                       int64_t units) {
  return tileBlocks(pr, bm, bn) >= units;
}

static bool tileFits(const ConvParams &pr, int64_t bm, int64_t bn,
                     int64_t units) {
  return pr.MPerGroup >= bm && tileCovers(pr, bm, bn, units);
}

// The WMMA kernels use the gfx11 and gfx12 matrix instructions, which are
// wave32; on any other target they compile to a trap (HIPDNN_HAS_WMMA). Every
// dispatch to one of them has to check this, so that fp16 falls to the scalar
// rungs, which are templated on the element type.
static bool wmmaSupported() { return hipdnn_device_has_wmma(); }

// fp16 gets first refusal on the matrix cores; everything else, and every fp16
// shape too small for a WMMA tile, falls through to the scalar ladder.
template <typename T>
static bool launchWmmaIfProfitable(hipStream_t, const void *, const void *,
                                   const void *, void *, const ConvParams &,
                                   int64_t, const WorkspaceSource &) {
  return false;
}

template <>
bool launchWmmaIfProfitable<__half>(hipStream_t stream, const void *x,
                                    const void *w, const void *bias, void *y,
                                    const ConvParams &pr, int64_t units,
                                    const WorkspaceSource &wsrc) {
  if (!wmmaSupported()) return false;
  // Every coverage test below is in CUs. The rungs were originally calibrated
  // against deviceUnitCount()'s WGPs, which asked each tile for half the grid
  // the test was written to demand, and the effect was not that tiles were
  // accepted too readily in general -- it was that the wide tiles were accepted
  // on shapes far too small for them.
  //
  // Replaying the ladder over a per-shape sweep of every block shape puts
  // numbers on it. On yolov5lu the wide rungs took shapes making 8 to 28 blocks
  // and lost 1.06x-1.71x to a narrower tile; raising the bar to CUs and letting
  // those shapes fall to 128x128 recovers 22.0 ms to 20.8 against a per-shape
  // optimum of 20.3, and esrgan does not move because the window kernel already
  // has all of it. The search covered every rung order that promotes one rung
  // and every threshold in {0, 0.4x, 1x, 2x} per rung; this was the best, and
  // the rung order it kept is the one already written here.
  //
  // Because the last rung is ungated this always dispatches for fp16, so the
  // caller's second pass and its scalar rungs are now unreachable for __half.
  // That is the intent: the second pass exists to keep small shapes off
  // conv_direct, and a WMMA tile does that better than a scalar one.
  const int64_t cus = units * cusPerUnit();
  const SplitEnv env{wsrc, cus};
  // The 3x3 "same" convolutions take the specialised window kernel, with the
  // tile picked by map width so few of its columns fall off the map; maps up
  // to 8 wide pack two images into one 8x8 tile when there are two, and the
  // widest tile whose width divides the map's is used above that. On a 48-wide
  // map the 32-wide tile wastes a third of its columns and loses to
  // conv_window_kernel. A single image gets an 8x8 tile of its own rather
  // than half of a two-image one, whose other half would be computed and
  // dropped. Widths that are not a multiple of 16 take one 8-row strip as wide
  // as 40 or 24 when that divides the map: a 16-row tile leaves a third of a
  // 24-high map and a sixth of a 40-high one off the map, and an 8x8 tile
  // re-reads its window halo too often to make up for it.
  //
  // Prefetch is on from 128 output channels; below that a tile has a single
  // row block, nothing shares its window, and prefetch's registers cost more
  // occupancy than they hide. A grid of at most one block per CU with no more
  // than 256 input channels keeps it off too: split, each block walks only a
  // few slices, too few for the next one's load to have anything to hide
  // behind, and with prefetch the 24x24 maps with 128 and 256 channels took up
  // to 1.3x as long. The grid is counted in 64-row blocks of one image each,
  // so the two-image 8x8 tile, whose blocks hold two, keeps prefetch off only
  // up to half a block per CU.
  //
  // Where prefetch is on, row blocks share a window, so a wave takes
  // two fragment rows to reuse each window fragment, and on the 16- to
  // 32-wide tiles a 128-row block halves the window re-reads across output
  // channels -- when it leaves no partial row block and still makes enough
  // blocks to keep half the device busy. One image on an 8x8 tile already
  // has as many waves as fragment columns, so it keeps one fragment row.
  // The 8x32 tile short of a 128-row block and the 8x40 strip make enough
  // blocks to hide their loads by occupancy, so they run without prefetch and
  // with one fragment row.
  if (window3x3Eligible(pr, x, w)) {
    const auto heavy = [&](int64_t th, int64_t tw) {
      return pr.MPerGroup >= 128 &&
             (pr.Cin > 256 || windowCovers(pr, 64, th, tw, cus + 1));
    };
    const auto rows128 = [&](int64_t th, int64_t tw) {
      return pr.MPerGroup % 128 == 0 && windowCovers(pr, 128, th, tw, cus / 2);
    };
    if (pr.out1 <= 8 && pr.N >= 2) {
      if (heavy(8, 8))
        launchWindow3x3<64, 8, 8, 2, 2, 2, true>(stream, x, w, bias, y, pr,
                                                 env);
      else
        launchWindow3x3<64, 8, 8, 2, 1, 4, false>(stream, x, w, bias, y, pr,
                                                  env);
    } else if (pr.out1 <= 8) {
      launchWindow3x3Tile<64, 8, 8, 1, 2>(stream, x, w, bias, y, pr, env,
                                          heavy(8, 8));
    } else if (pr.out1 % 16 != 0 && pr.out1 % 40 == 0) {
      launchWindow3x3<64, 8, 40, 1, 1, 4, false>(stream, x, w, bias, y, pr,
                                                 env);
    } else if (pr.out1 % 16 != 0 && pr.out1 % 24 == 0) {
      if (heavy(8, 24) && rows128(8, 24))
        launchWindow3x3<128, 8, 24, 1, 2, 4, true>(stream, x, w, bias, y, pr,
                                                   env);
      else
        launchWindow3x3Tile<64, 8, 24, 1, 4>(stream, x, w, bias, y, pr, env,
                                             heavy(8, 24));
    } else if (pr.out1 % 16 != 0) {
      launchWindow3x3Tile<64, 16, 8, 1, 4>(stream, x, w, bias, y, pr, env,
                                           heavy(16, 8));
    } else if (pr.out1 < 32 || pr.out1 % 32 != 0) {
      if (!heavy(16, 16))
        launchWindow3x3<64, 16, 16, 1, 1, 4, false>(stream, x, w, bias, y, pr,
                                                    env);
      else if (rows128(16, 16))
        launchWindow3x3<128, 16, 16, 1, 2, 4, true>(stream, x, w, bias, y, pr,
                                                    env);
      else
        launchWindow3x3<64, 16, 16, 1, 2, 2, true>(stream, x, w, bias, y, pr,
                                                   env);
    } else if (heavy(8, 32) && rows128(8, 32)) {
      launchWindow3x3<128, 8, 32, 1, 2, 4, true>(stream, x, w, bias, y, pr,
                                                 env);
    } else {
      launchWindow3x3<64, 8, 32, 1, 1, 4, false>(stream, x, w, bias, y, pr,
                                                 env);
    }
    return true;
  }
  // The window-staging kernel gets first refusal on the multi-tap 2-D shapes.
  // Every tile below re-reads the input once per kernel tap, and on those
  // shapes that amplification -- not arithmetic, not occupancy -- is what the
  // runtime is made of, so a tile that removes it wins by more than any tile
  // that does not can make up. Measured against the best tile below on all 22
  // eligible shapes in esrgan and yolov5lu, it wins on 21 by 1.08x to 1.96x,
  // and by 1.6x-1.9x on esrgan's RRDB convolutions, which are the bulk of that
  // model.
  //
  // The exception is the shape it also has a rule against: a channel slice is
  // a 16-wide WMMA fragment, so a convolution with fewer than 16 input channels
  // per group stages mostly zeroes and contracts over them too. esrgan's input
  // conv is 3->64 and measures 0.83x, so require a full fragment's worth of
  // channels. That is a profitability test and lives here rather than in
  // windowEligible, which is only about what the kernel can compute at all.
  //
  // Widest row block first, for the usual reason -- the window is staged once
  // per tile row, so fewer rows is less of the cost this kernel exists to
  // avoid -- but only while the grid still covers the device, because a 16x16
  // output tile makes few blocks on a 20x20 feature map.
  if (windowEligible(pr) && pr.CinPerGroup >= kWmma) {
    if (pr.MPerGroup >= 64 && windowCovers(pr, 64, 16, 16, cus)) {
      launchWindow<64, 16, 16, 2, 4>(stream, x, w, bias, y, pr, env);
      return true;
    }
    if (pr.MPerGroup >= 32) {
      launchWindow<32, 8, 32, 2, 2>(stream, x, w, bias, y, pr, env);
      return true;
    }
  }
  // The 4x4 wave tile issues 16 WMMAs off 8 fragment loads where 4x2 issues 8
  // off 6, so it asks much less of LDS per unit of matrix-core work -- but it
  // doubles the accumulator register count, which costs occupancy, and it
  // halves the number of blocks.
  //
  // Which of those wins is decided by the row count, and measurably so. Below
  // a few hundred output channels there are few tile rows, so the swizzle group
  // is shallow and every block re-reads much of the im2col matrix: doubling BN
  // cuts that in half and the LDS relief is free (whisper80 384/512 gain
  // 15-20%). With a thousand-odd channels there is no shortage of blocks, the
  // reduction is long enough that hiding the filter loads is what matters, and
  // the lost occupancy dominates (whisper_l1 loses 33%).
  if (pr.MPerGroup <= 512 && tileFits(pr, 128, 256, cus)) {
    launchWmma<128, 256, 4, 4>(stream, x, w, bias, y, pr, env);
    return true;
  }
  // A taller row tile, for the shapes with many output channels. What this buys
  // is not arithmetic but traffic: the im2col matrix is re-read once per tile
  // row, and it is never materialised, so each re-read is a fresh gather out of
  // the input. Halving the number of tile rows halves the dominant cost of the
  // kernel -- on whisper_l1 the gather is 51% of the runtime, moving 236 MB for
  // 21 MB of unique data at close to what the memory system can deliver, so
  // there is nothing to win by making it faster, only by doing less of it.
  if (tileFits(pr, 256, 128, cus)) {
    launchWmma<256, 128, 4, 2>(stream, x, w, bias, y, pr, env);
    return true;
  }
  // No coverage test on this one, deliberately. It is the general-purpose tile
  // rather than a specialised one, and the sweep says it is what a shape that
  // fails the two rungs above should get: across yolov5lu's 1x1 shapes and its
  // strided 3x3s it is the best measured tile or within a few percent of it,
  // even at 8 blocks on a 40-CU device. Gating it only pushes those shapes onto
  // the narrow rungs, which is where the 1.3x-1.7x losses were.
  if (pr.MPerGroup >= 128) {
    launchWmma<128, 128, 4, 2>(stream, x, w, bias, y, pr, env);
    return true;
  }
  // 64 rows, for the shapes with too few output channels for a 128-row tile but
  // enough to waste half of a 32-row one. Two things make this worth its own
  // rung rather than letting 32x256 take it.
  //
  // The im2col matrix is re-gathered once per tile row and is never
  // materialised, so tile rows are the multiplier on the dominant cost of this
  // kernel. At 64 output channels, 32x256 needs two rows and this needs one --
  // half the gather.
  //
  // It also issues more matrix-core work per LDS fragment load: a 2x4 wave tile
  // is 8 WMMAs off 6 fragments where 2x2 is 4 off 4. That ratio is what the
  // narrow tiles are short of, and it cannot be had at BM=32, where the B-stage
  // mapping (one column per thread) pins the block at 256 threads and so pins
  // WM*WN at 4.
  //
  // esrgan is the shape that wants it: 69 of its convs are 192->64 at 250x250,
  // its most expensive by a wide margin, and they sit exactly on this rung.
  if (tileFits(pr, 64, 256, cus)) {
    launchWmma<64, 256, 2, 4>(stream, x, w, bias, y, pr, env);
    return true;
  }
  // Narrow row block for the grouped and low-channel-count shapes -- the audio
  // encoder's second conv has 32 output channels and would throw away three
  // quarters of a 128-row tile.
  if (tileFits(pr, 32, 256, cus)) {
    launchWmma<32, 256, 2, 2>(stream, x, w, bias, y, pr, env);
    return true;
  }
  // Fewer output channels than any tile above has rows. The alternative is
  // conv_direct -- one thread per output element, decoding the contraction
  // index on every tap -- and a 16-row tile beats it even when most of those
  // rows are padding, because wasted matrix-core work is nearly free and the
  // decode is not. This is the only rung that does not require its rows to be
  // live; the staging zeroes the missing ones and the store skips them.
  //
  // esrgan is what makes it worth having: its output conv is 64->3 at
  // 1000x1000, and on the direct path that single node costs more than any
  // other conv in the model.
  //
  // Ungated, so this is the floor and no fp16 shape reaches the scalar ladder.
  // With the tests above stated in CUs two yolov5lu shapes fell off the end,
  // and the scalar path is not what a shape the matrix cores can take should
  // get -- a tile that wastes most of its rows still beats conv_direct.
  launchWmma<16, 256, 1, 2>(stream, x, w, bias, y, pr, env);
  return true;
}

// ---------------------------------------------------------------------------
// Split-K for the scalar tiles
// ---------------------------------------------------------------------------
//
// A convolution with few output positions and a long reduction -- a 3x3 over
// 512 channels at 7x7 is K = 4608 for only 49 columns -- makes a handful of
// blocks under every tile, so most of the device idles while each block walks
// the whole reduction. Cutting the reduction across blockIdx.y turns that
// length into parallelism: each slice writes a partial sum to the workspace and
// a small reduce kernel adds them (and the bias).
//
// The cost is a round trip through the workspace and a second launch, so it is
// only worth it when the tile grid is badly short of the device, and the slices
// must stay long enough to amortise their own prologue.

// The tiles split-K may use, widest first. The planner reads bm and bn from a
// row and launchSplitK instantiates the kernel with all four from the same row,
// so the two cannot drift apart.
struct SplitTile {
  int bm, bn, tm, tn;
};
constexpr SplitTile kSplitTiles[] = {
    {128, 128, 8, 8}, {64, 64, 4, 4}, {32, 128, 2, 8}, {32, 32, 2, 2}};
constexpr int kSplitTileCount =
    static_cast<int>(sizeof(kSplitTiles) / sizeof(kSplitTiles[0]));

struct SplitPlan {
  int tile = -1; // index into kSplitTiles; -1 = do not split
  int split = 1;
  int64_t chunk = 0;
};

// Picks a tile and a split for a grid short of `target`, two blocks per CU. The
// ladder asks one per unit, so some shapes it would accept split here. Tiles are
// tried widest first, and the first that reaches `target` blocks wins -- a wider
// tile does more FMAs per LDS read -- otherwise the one that gets closest.
// Tiles more than twice as wide as the output are skipped: a 128-column tile on
// a 49-column output spends most of every block on columns that do not exist.
// `*outBytes` is the workspace the returned plan needs.
static SplitPlan planSplitK(const ConvParams &pr, int64_t cus,
                            int64_t *outBytes) {
  SplitPlan best;
  *outBytes = 0;
  if (pr.MPerGroup < 32 || pr.K < 2 * kSplitMinTaps) return best;
  const int64_t target = 2 * cus;
  const int64_t bytesPerSlice = pr.N * pr.Cout * pr.Nout * 4;
  int64_t bestBlocks = 0;
  for (int id = 0; id < kSplitTileCount; ++id) {
    const SplitTile &c = kSplitTiles[id];
    if (pr.MPerGroup < c.bm) continue;
    if (c.bn > 2 * pr.Nout) continue;
    const int64_t blocks = tileBlocks(pr, c.bm, c.bn);
    // A chunk is a multiple of BK: see the kernel.
    const SliceSplit sp = sliceSplit(blocks, pr.K, kBK, kSplitMinTaps, target,
                                     bytesPerSlice);
    if (blocks * sp.split > bestBlocks) {
      bestBlocks = blocks * sp.split;
      best.tile = id;
      best.split = sp.split;
      best.chunk = sp.chunk;
    }
    if (blocks * sp.split >= target) break;
  }
  if (best.tile < 0 || best.split <= 1) return SplitPlan{};
  *outBytes = best.split * bytesPerSlice;
  return best;
}

// The element types the scalar split-K path may run for. A type is added here
// together with a numeric test that reaches it, not because the shared
// template happens to compile for it: the path is correct only for the types it
// has been run on. bf16 is left out because no bf16 convolution can reach the
// runtime from a model yet, so nothing could exercise it.
template <typename T>
struct SplitKValidated : std::false_type {};
template <>
struct SplitKValidated<float> : std::true_type {};

template <typename T, int Id>
static void launchSplitTile(hipStream_t stream, const void *x, const void *w,
                            const void *bias, void *y, const ConvParams &pr,
                            const SplitPlan &plan, float *ws) {
  constexpr SplitTile t = kSplitTiles[Id];
  launchTile<T, t.bm, t.bn, t.tm, t.tn>(stream, x, w, bias, y, pr, plan.split,
                                        plan.chunk, ws);
}

// Launches the row of kSplitTiles that `plan.tile` names; false if there is no
// such row.
template <typename T, int... Ids>
static bool dispatchSplitTile(std::integer_sequence<int, Ids...>,
                              hipStream_t stream, const void *x, const void *w,
                              const void *bias, void *y, const ConvParams &pr,
                              const SplitPlan &plan, float *ws) {
  return ((plan.tile == Ids
               ? (launchSplitTile<T, Ids>(stream, x, w, bias, y, pr, plan, ws),
                  true)
               : false) ||
          ...);
}

template <typename T>
static hipError_t launchSplitK(hipStream_t stream, const void *x,
                               const void *w, const void *bias, void *y,
                               const ConvParams &pr, const SplitPlan &plan,
                               float *ws) {
  static_assert(SplitKValidated<T>::value,
                "split-K is enabled per element type; add this one to "
                "SplitKValidated together with a test that reaches it");
  if (!dispatchSplitTile<T>(std::make_integer_sequence<int, kSplitTileCount>{},
                            stream, x, w, bias, y, pr, plan, ws)) {
    // The planner only returns rows of kSplitTiles, so this is a bug, and
    // running any other tile would give a result nobody planned for.
    fprintf(stderr,
            "[custom_kernels] hip_conv: split-K plan names tile %d of %d\n",
            plan.tile, kSplitTileCount);
    return hipErrorInvalidValue;
  }
  return hipSuccess;
}

// Whether a convolution is the plain GEMM conv1x1_wmma_kernel computes: unit
// stride, no padding, so the output grid is the input grid and X is the B
// matrix as it lies. A is read with 16-byte loads and B with up to 16-byte ones,
// so the reduction must be a multiple of 8 and both tensors 16-byte aligned.
//
// It also wants a reduction deep enough to use its 64-tap step: with K = 64 the
// pipeline never gets going (one chunk, nothing to overlap) and with 32 half of
// it is padding, and the general kernel is as fast or faster there.
constexpr int64_t kConv1x1MinK = 128;

static bool conv1x1Eligible(const ConvParams &pr, const void *x,
                            const void *w) {
  return pr.kvol == 1 && pr.s0 == 1 && pr.s1 == 1 && pr.s2 == 1 && pr.p0 == 0 &&
         pr.p1 == 0 && pr.p2 == 0 && pr.Nout == pr.inPlane &&
         pr.CinPerGroup % 8 == 0 && pr.CinPerGroup >= kConv1x1MinK &&
         ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(w)) &
          15) == 0;
}

template <int VECB>
static void launchConv1x1Vec(hipStream_t stream, const void *x, const void *w,
                             const void *bias, void *y, const ConvParams &pr) {
  constexpr int kBM = 64, kBN = 64, kBKDepth = 64, kWavesM = 2, kWavesN = 2;
  logPick("1x1", pr);
  dim3 grid(static_cast<unsigned>((pr.Nout + kBN - 1) / kBN),
            static_cast<unsigned>((pr.MPerGroup + kBM - 1) / kBM),
            static_cast<unsigned>(pr.N * pr.group));
  hipLaunchKernelGGL(
      (conv1x1_wmma_kernel<kBM, kBN, kBKDepth, kWavesM, kWavesN, VECB>), grid,
      dim3(kWavesM * kWavesN * 32), 0, stream, static_cast<const __half *>(x),
      static_cast<const __half *>(w), static_cast<const __half *>(bias),
      static_cast<__half *>(y), pr);
}

static void launchConv1x1(hipStream_t stream, const void *x, const void *w,
                          const void *bias, void *y, const ConvParams &pr) {
  if (pr.Nout % 8 == 0)
    launchConv1x1Vec<8>(stream, x, w, bias, y, pr);
  else if (pr.Nout % 4 == 0)
    launchConv1x1Vec<4>(stream, x, w, bias, y, pr);
  else
    launchConv1x1Vec<1>(stream, x, w, bias, y, pr);
}

// Whether a convolution too narrow for every scalar tile is big enough for a
// tile to beat conv_direct. Below about a million multiply-accumulates the
// whole problem is a few microseconds and launch overhead decides, so the
// simple kernel stays.
static bool smallMTileWorthwhile(const ConvParams &pr) {
  constexpr int64_t kMinMacs = int64_t(1) << 20;
  return pr.N * pr.Cout * pr.Nout * pr.K >= kMinMacs;
}

template <typename T>
static int launch(hipStream_t stream, const void *x, const void *w,
                  const void *bias, void *y, const ConvParams &pr,
                  const WorkspaceSource &wsrc) {
  const int64_t totalOut = pr.N * pr.Cout * pr.Nout;
  if (totalOut <= 0 || pr.K <= 0) return 0;
  (void)hipGetLastError(); // so the check after the launch sees only ours

  const int64_t units = deviceUnitCount();

  (void)hipGetLastError();

  // Depthwise first: M == 1 per group clears no tile in the ladder, and the
  // contraction is shared by the whole block, which neither tiled kernel can
  // exploit and conv_direct pays for on every tap.
  if (isDepthwise(pr)) {
    logPick("depthwise", pr);
    launchDepthwiseForShape<T>(stream, x, w, bias, y, pr);
    hipError_t derr = hipGetLastError();
    if (derr != hipSuccess) {
      fprintf(stderr, "[custom_kernels] hip_conv depthwise launch failed: %s\n",
              hipGetErrorString(derr));
    }
    return static_cast<int>(derr);
  }

  if constexpr (std::is_same<T, __half>::value) {
    // A WMMA kernel like the ladder's, so it needs the same device check.
    if (wmmaSupported() && conv1x1Eligible(pr, x, w)) {
      launchConv1x1(stream, x, w, bias, y, pr);
      const hipError_t cerr = hipGetLastError();
      if (cerr != hipSuccess)
        fprintf(stderr, "[custom_kernels] hip_conv 1x1 launch failed: %s\n",
                hipGetErrorString(cerr));
      return static_cast<int>(cerr);
    }
  }

  // Split-K, for grids short of two blocks per CU. fp16 has its own kernels
  // below.
  if constexpr (SplitKValidated<T>::value) {
    int64_t wsBytes = 0;
    const SplitPlan plan = planSplitK(pr, units * cusPerUnit(), &wsBytes);
    if (plan.tile >= 0) {
      if (float *ws = wsrc.get(static_cast<size_t>(wsBytes))) {
        hipError_t serr = launchSplitK<T>(stream, x, w, bias, y, pr, plan, ws);
        if (serr == hipSuccess)
          serr = hipGetLastError();
        if (serr != hipSuccess)
          fprintf(stderr, "[custom_kernels] hip_conv split-K launch failed: %s\n",
                  hipGetErrorString(serr));
        return static_cast<int>(serr);
      }
    }
  }

  // Two passes over the ladder. The first asks a tile shape to cover the
  // device. The second accepts whatever grid it gets: the 32x128 or 32x32 tile
  // by block count, or for outputs narrower than any tile the 64x64 tile with
  // dead rows (once the problem is large enough to beat it) and conv_direct
  // below that.
  //
  // The second pass exists because coverage is the wrong thing to insist on
  // when the problem is small. A shape with few output channels over a small
  // feature map produces few blocks under every tile, so a single-pass ladder
  // rejects all of them and lands on conv_direct -- and conv_direct is not a
  // small-problem kernel, it is a no-reuse one: a thread per output element,
  // re-decoding the contraction index and re-reading the input on every tap.
  // The ssd detection heads are the case that shows the difference. A 1024
  // -channel 10x10 feature map into 126 channels gathers 227 MB on the direct
  // path against roughly 12 MB tiled, and measures 2.95 ms against MIOpen's
  // 0.24. Half an idle device running a kernel with reuse beats a full one
  // running a kernel without it.
  for (int pass = 0; pass < 2; ++pass) {
    const int64_t need = pass == 0 ? units : 1;
    if (launchWmmaIfProfitable<T>(stream, x, w, bias, y, pr, need, wsrc)) {
      hipError_t err = hipGetLastError();
      if (err != hipSuccess)
        fprintf(stderr, "[custom_kernels] hip_conv launch failed: %s\n",
                hipGetErrorString(err));
      return static_cast<int>(err);
    }
    // Pass 0: widest scalar tile that covers the device, then narrower ones. A
    // wider tile does more FMAs per LDS read -- 8x8 does 64 per 16, where 4x4
    // does 16 per 8 -- and measured across simplebev's 31 shapes the widest one
    // that fits is indeed the fastest: 277 ms on 128x128 against 335 on 64x64
    // and 612 on 32x128, and the ladder lands within noise of picking the best
    // tile for every shape individually.
    //
    // That ordering was wrong for as long as the register tile spilled. With
    // the contraction loop fully unrolled the 8x8 tile ran at 5 waves/SIMD out
    // of scratch and lost by up to 2.3x to 4x4, which reads as "the narrow
    // tile is better" and is really "the wide tile is broken". The unroll
    // comment in conv_tiled_kernel has the numbers. Reorder these rungs only
    // against a sweep taken with a kernel that does not spill.
    if (pass == 0) {
      if (tileFits(pr, 128, 128, units)) {
        launchTile<T, 128, 128, 8, 8>(stream, x, w, bias, y, pr);
        break;
      }
      if (tileFits(pr, 64, 64, units)) {
        launchTile<T, 64, 64, 4, 4>(stream, x, w, bias, y, pr);
        break;
      }
      if (tileFits(pr, 32, 128, units)) {
        launchTile<T, 32, 128, 2, 8>(stream, x, w, bias, y, pr);
        break;
      }
      continue;
    }

    // Pass 1: no tile covers the device, so the widest-first order above would
    // leave most of it idle: a 256-channel 14x14 output is 4 blocks at 128x128
    // but 56 at 32x32. Take the 32x128 tile, or the 32x32 tile when it makes
    // more than twice as many blocks, since its register tile does half the
    // FMAs per LDS read. A 64x64 or 128x128 tile never makes more blocks than
    // 32x32, since each of its sides is at least as long, so they are not
    // candidates here.
    if (pr.MPerGroup >= 32) {
      if (tileBlocks(pr, 32, 32) > 2 * tileBlocks(pr, 32, 128)) {
        launchTile<T, 32, 32, 2, 2>(stream, x, w, bias, y, pr);
      } else {
        launchTile<T, 32, 128, 2, 8>(stream, x, w, bias, y, pr);
      }
      break;
    }
    if (smallMTileWorthwhile(pr)) {
      // Fewer output channels than the smallest tile has rows. The tile still
      // reuses each staged input slice across its block, which conv_direct does
      // not, and its dead rows are zero-filled on load and skipped on store.
      launchTile<T, 64, 64, 4, 4>(stream, x, w, bias, y, pr);
      break;
    }
    logPick("direct", pr);
    const int block = 256;
    const int64_t grid = (totalOut + block - 1) / block;
    hipLaunchKernelGGL(conv_direct_kernel<T>, dim3(static_cast<unsigned>(grid)),
                       dim3(block), 0, stream, static_cast<const T *>(x),
                       static_cast<const T *>(w), static_cast<const T *>(bias),
                       static_cast<T *>(y), pr, totalOut);
  }

  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
    fprintf(stderr, "[custom_kernels] hip_conv launch failed: %s\n",
            hipGetErrorString(err));
  }
  return static_cast<int>(err);
}

} // namespace

// Rank-2 NCHW convolution accumulated in int64. The float conv kernel converts
// every dtype through to_float, which is not an int32 dot product. Stores the
// low 32 bits, matching an ONNX int32 accumulator that is allowed to wrap.
__global__ void conv_i32_nchw_kernel(
    const int32_t *__restrict__ input, const int32_t *__restrict__ weight,
    const int32_t *__restrict__ bias, int32_t *__restrict__ output, int64_t N,
    int64_t Cin, int64_t Cout, int64_t H, int64_t W, int64_t OH, int64_t OW,
    int64_t KH, int64_t KW, int64_t SH, int64_t SW, int64_t PH, int64_t PW,
    int64_t DH, int64_t DW, int64_t group) {
  const int64_t total = N * Cout * OH * OW;
  const int64_t stride =
      static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);
  const int64_t coutPerGroup = Cout / group;
  const int64_t cinPerGroup = Cin / group;
  for (int64_t idx =
           static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < total; idx += stride) {
    int64_t ow = idx % OW;
    int64_t tmp = idx / OW;
    int64_t oh = tmp % OH;
    tmp /= OH;
    int64_t oc = tmp % Cout;
    int64_t n = tmp / Cout;
    int64_t g = oc / coutPerGroup;
    int64_t icBase = g * cinPerGroup;
    int64_t acc = 0;
    for (int64_t ic = 0; ic < cinPerGroup; ++ic) {
      for (int64_t kh = 0; kh < KH; ++kh) {
        int64_t ih = oh * SH - PH + kh * DH;
        if (ih < 0 || ih >= H)
          continue;
        for (int64_t kw = 0; kw < KW; ++kw) {
          int64_t iw = ow * SW - PW + kw * DW;
          if (iw < 0 || iw >= W)
            continue;
          int64_t inOff = ((n * Cin + (icBase + ic)) * H + ih) * W + iw;
          int64_t wOff = ((oc * cinPerGroup + ic) * KH + kh) * KW + kw;
          acc += static_cast<int64_t>(input[inOff]) *
                 static_cast<int64_t>(weight[wOff]);
        }
      }
    }
    if (bias)
      acc += bias[oc];
    output[((n * Cout + oc) * OH + oh) * OW + ow] = static_cast<int32_t>(acc);
  }
}

static int launch_conv_i32(void *stream, const void *input, const void *weights,
                           const void *bias, void *output, int spatial_rank,
                           int64_t N, int64_t Cin, int64_t Cout, int64_t in_d0,
                           int64_t in_d1, int64_t in_d2, int64_t out_d0,
                           int64_t out_d1, int64_t out_d2, int64_t k0,
                           int64_t k1, int64_t k2, int64_t s0, int64_t s1,
                           int64_t s2, int64_t p0, int64_t p1, int64_t p2,
                           int64_t dil0, int64_t dil1, int64_t dil2,
                           int64_t group) {
  if (spatial_rank != 2 || in_d2 != 1 || out_d2 != 1 || k2 != 1 || s2 != 1 ||
      dil2 != 1 || p2 != 0) {
    fprintf(stderr,
            "[custom_kernels] hip_conv: i32 supports spatial rank 2 only\n");
    return -1;
  }
  if (N < 0 || Cin < 0 || Cout < 0 || in_d0 < 0 || in_d1 < 0 || out_d0 < 0 ||
      out_d1 < 0 || k0 < 1 || k1 < 1 || s0 < 1 || s1 < 1 || dil0 < 1 ||
      dil1 < 1) {
    fprintf(stderr, "[custom_kernels] hip_conv: invalid i32 geometry\n");
    return -1;
  }
  if (N == 0 || Cout == 0 || out_d0 == 0 || out_d1 == 0)
    return 0;

  constexpr int kBlock = 256;
  const int64_t total = N * Cout * out_d0 * out_d1;
  int64_t grid = (total + kBlock - 1) / kBlock;
  if (grid > 65535)
    grid = 65535;
  hipStream_t hipStream = static_cast<hipStream_t>(stream);
  (void)hipGetLastError();
  hipLaunchKernelGGL(
      conv_i32_nchw_kernel, dim3(static_cast<unsigned>(grid)), dim3(kBlock), 0,
      hipStream, static_cast<const int32_t *>(input),
      static_cast<const int32_t *>(weights), static_cast<const int32_t *>(bias),
      static_cast<int32_t *>(output), N, Cin, Cout, in_d0, in_d1, out_d0,
      out_d1, k0, k1, s0, s1, p0, p1, dil0, dil1, group);
  hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "[custom_kernels] hip_conv i32 launch failed: %s\n",
            hipGetErrorString(err));
  return static_cast<int>(err);
}

extern "C" int hip_conv(void *stream, const void *input, const void *weights,
                        const void *bias, void *output, int hip_dtype,
                        int spatial_rank, int64_t N, int64_t Cin, int64_t Cout,
                        int64_t in_d0, int64_t in_d1, int64_t in_d2,
                        int64_t out_d0, int64_t out_d1, int64_t out_d2,
                        int64_t k0, int64_t k1, int64_t k2, int64_t s0,
                        int64_t s1, int64_t s2, int64_t p0, int64_t p1,
                        int64_t p2, int64_t dil0, int64_t dil1, int64_t dil2,
                        int64_t group, hip_conv_workspace_fn workspace_fn,
                        void *workspace_ctx) {
  if (spatial_rank < 1 || spatial_rank > 3) {
    fprintf(stderr, "[custom_kernels] hip_conv: unsupported spatial_rank=%d\n",
            spatial_rank);
    return -1;
  }
  if (!input || !weights || !output) {
    fprintf(stderr, "[custom_kernels] hip_conv: null input/weights/output\n");
    return -1;
  }
  if (group < 1 || Cin % group != 0 || Cout % group != 0) {
    fprintf(stderr,
            "[custom_kernels] hip_conv: group=%lld does not divide Cin=%lld / "
            "Cout=%lld\n",
            (long long)group, (long long)Cin, (long long)Cout);
    return -1;
  }
  if (hip_dtype == HIP_DTYPE_INT32)
    return launch_conv_i32(stream, input, weights, bias, output, spatial_rank,
                           N, Cin, Cout, in_d0, in_d1, in_d2, out_d0, out_d1,
                           out_d2, k0, k1, k2, s0, s1, s2, p0, p1, p2, dil0,
                           dil1, dil2, group);

  ConvParams pr{};
  pr.N = N;
  pr.Cin = Cin;
  pr.Cout = Cout;
  pr.group = group;
  pr.CinPerGroup = Cin / group;
  pr.MPerGroup = Cout / group;
  pr.in0 = in_d0;  pr.in1 = in_d1;  pr.in2 = in_d2;
  pr.in0i = static_cast<int32_t>(in_d0);
  pr.in1i = static_cast<int32_t>(in_d1);
  pr.in2i = static_cast<int32_t>(in_d2);
  pr.out0 = out_d0; pr.out1 = out_d1; pr.out2 = out_d2;
  pr.k0 = k0; pr.k1 = k1; pr.k2 = k2;
  pr.s0 = s0; pr.s1 = s1; pr.s2 = s2;
  pr.p0 = p0; pr.p1 = p1; pr.p2 = p2;
  pr.d0 = dil0; pr.d1 = dil1; pr.d2 = dil2;
  pr.kvol = k0 * k1 * k2;
  pr.K = pr.CinPerGroup * pr.kvol;
  pr.Nout = out_d0 * out_d1 * out_d2;
  pr.inPlane = in_d0 * in_d1 * in_d2;
  pr.k1k2 = k1 * k2;
  pr.out1out2 = out_d1 * out_d2;
  pr.rKvol = makeFastDiv(pr.kvol);
  pr.rK1k2 = makeFastDiv(pr.k1k2);
  pr.rK2 = makeFastDiv(k2);
  pr.rOut1out2 = makeFastDiv(pr.out1out2);
  pr.rOut2 = makeFastDiv(out_d2);

  // The innermost spatial axis is the last one the caller actually used; the
  // trailing axes it filled with extent 1 contribute nothing to `lin`, so that
  // axis is the one with unit stride in it. Advancing the output position by one
  // then advances the input offset by exactly its stride, which is what makes a
  // run of adjacent columns a contiguous read.
  const int inner = spatial_rank - 1;
  const int64_t innerIn = inner == 2 ? in_d2 : (inner == 1 ? in_d1 : in_d0);
  const int64_t innerOut = inner == 2 ? out_d2 : (inner == 1 ? out_d1 : out_d0);
  const int64_t innerS = inner == 2 ? s2 : (inner == 1 ? s1 : s0);
  pr.innerAxis = inner;
  pr.innerIni = static_cast<int32_t>(innerIn);
  pr.innerOut = innerOut;
  pr.rInnerOut = makeFastDiv(innerOut > 0 ? innerOut : 1);
  // Runs are only contiguous at unit stride, and only worth forming when a row
  // is at least one run long. Everything else keeps the scalar stage.
  pr.innerVec = (innerS == 1 && innerOut >= 8 && pr.Nout > 0) ? 1 : 0;

  CUSTOM_KERNELS_DEBUG_LOG(
      "[custom_kernels] hip_conv: dtype=%d spatial_rank=%d N=%lld Cin=%lld "
      "Cout=%lld group=%lld in=[%lld,%lld,%lld] out=[%lld,%lld,%lld] "
      "k=[%lld,%lld,%lld] s=[%lld,%lld,%lld] pbegin=[%lld,%lld,%lld] "
      "dil=[%lld,%lld,%lld] bias=%s\n",
      hip_dtype, spatial_rank, (long long)N, (long long)Cin, (long long)Cout,
      (long long)group, (long long)in_d0, (long long)in_d1, (long long)in_d2,
      (long long)out_d0, (long long)out_d1, (long long)out_d2, (long long)k0,
      (long long)k1, (long long)k2, (long long)s0, (long long)s1,
      (long long)s2, (long long)p0, (long long)p1, (long long)p2,
      (long long)dil0, (long long)dil1, (long long)dil2,
      bias ? "yes" : "null");

  hipStream_t hip_stream = static_cast<hipStream_t>(stream);
  const WorkspaceSource wsrc{workspace_fn, workspace_ctx};
  switch (hip_dtype) {
    case HIP_DTYPE_FLOAT32:
      return launch<float>(hip_stream, input, weights, bias, output, pr, wsrc);
    case HIP_DTYPE_FLOAT16:
      return launch<__half>(hip_stream, input, weights, bias, output, pr, wsrc);
    case HIP_DTYPE_BFLOAT16:
      return launch<hip_bfloat16>(hip_stream, input, weights, bias, output, pr,
                                  wsrc);
    default:
      fprintf(stderr, "[custom_kernels] hip_conv: unsupported dtype=%d\n",
              hip_dtype);
      return -1;
  }
}
#endif // !defined(HIP_EP_DEVICE_ONLY)
