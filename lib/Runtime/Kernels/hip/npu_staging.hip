/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/*
 * GPU staging kernels for the XDNA2 NPU prefill offload (see npu_kernels.h).
 *
 * These translate between device tensors and the NPU kernel's ATB tile
 * streams. The layout math is a direct port of the scalar reference that was
 * proven byte-identical against the runtime_k kernel (prefill-2x/npu/ws1:
 * full-GEMM check + delta probes), so keep any edit here mirrored there.
 *
 * v8bfp16ebs8 block: 8 values -> 9 bytes [shared_exp, m0..m7]; value =
 * int8 mantissa * 2^(shared_exp-127) / 64, mantissa truncated (AIE semantics).
 *
 * A stream: 128(M) x 64(K) tiles row-major; inside a tile, an 8x8 grid of
 *   2x1 vertically stacked 8x8 sub-blocks, row-major inside.
 * B stream: weights W[N][K] transposed to B[k][n]; 64(K) x 128(N) tiles
 *   COLUMN-major over (K/64, N/128); inside, 1x2 horizontally stacked
 *   sub-blocks, column-major inside.
 * C stream: 512 x 128 tiles row-major over (M/512, N/128); inside, 2x2
 *   super-blocks of 8x8 blocks, row-major inside.
 */

#include "npu_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdio>

namespace {

constexpr int kTileM = 128;
constexpr int kTileK = 64;
constexpr int kTileN = 128;
constexpr int kTileBytes = kTileM * kTileK / 8 * 9; // 9216
constexpr int kBlkBytes = 8 * 9;                    // 72
constexpr int kRowsPerLaunch = 4096;                // fixed by the xclbin
constexpr int kColsPerSlice = 1024;                 // fixed by the xclbin

// One 8-value group -> 9-byte v8bfp16ebs8 block. Bit-exact port of the
// scalar reference (truncation, two's complement, arithmetic shift).
__device__ __forceinline__ void encode_block8(const float *x, uint8_t *out) {
  uint32_t exp[8], mant[8], sgn[8], max_exp = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const uint32_t u = __float_as_uint(x[i]);
    exp[i] = (u >> 23) & 0xFF;
    sgn[i] = u >> 31;
    mant[i] = u & 0x007FFFFF;
    if (exp[i])
      mant[i] |= 0x00800000;
    if (max_exp < exp[i])
      max_exp = exp[i];
  }
  out[0] = static_cast<uint8_t>(max_exp);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (exp[i] >= 255) { // inf/nan -> 0 (matches the scalar reference)
      out[1 + i] = 0;
      continue;
    }
    const uint32_t m = sgn[i] ? (~mant[i] + 1u) : mant[i];
    int8_t v = static_cast<int8_t>(m >> 17);
    if (max_exp - exp[i] >= 32)
      v = sgn[i] ? static_cast<int8_t>(0xFF) : 0;
    else
      v = static_cast<int8_t>(v >> (max_exp - exp[i])); // arithmetic
    out[1 + i] = static_cast<uint8_t>(v);
  }
}

__device__ __forceinline__ float block_scale(uint8_t e) {
  // e >= 255 means the block held inf/nan (mantissas are 0 there); 0 keeps
  // the decode 0*finite instead of 0*inf = NaN, matching the scalar path.
  if (e >= 255)
    return 0.0f;
  return ldexpf(1.0f, static_cast<int>(e) - 127) * 0.015625f; // /64
}

// A: one thread per output group (8 consecutive k of one row).
// Thread order matches the scalar PackA loops: ri fastest, then bis, sbc, sbr.
__global__ void npu_pack_a_f16_kernel(const __half *__restrict__ A, int lda,
                                      int l1_cols, uint8_t *__restrict__ dst) {
  const int c = blockIdx.x; // K tile
  const int r = blockIdx.y; // M tile (32 for M=4096)
  const int t = threadIdx.x;
  const int ri = t & 7;
  const int bis = (t >> 3) & 1;
  const int sbc = (t >> 4) & 7;
  const int sbr = (t >> 7) & 7;

  const int row = r * kTileM + sbr * 16 + bis * 8 + ri;
  const int col = c * kTileK + sbc * 8;
  float v[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    v[i] = __half2float(A[(int64_t)row * lda + col + i]);

  const int64_t tile = (int64_t)r * l1_cols + c;
  const int blk = (sbr * 8 + sbc) * 2 + bis;
  encode_block8(v, dst + tile * kTileBytes + blk * kBlkBytes + ri * 9);
}

// B: one thread per output group (8 consecutive k of one weight row n).
// Thread order matches the scalar PackB loops: ci fastest, then bis, sbr, sbc.
__global__ void npu_pack_b_q4_kernel(const uint8_t *__restrict__ Bq4,
                                     const __half *__restrict__ scales,
                                     const __half *__restrict__ zeros, int K,
                                     int block_size, int l1_rows,
                                     uint8_t *__restrict__ dst) {
  const int lr = blockIdx.x; // K tile
  const int lc = blockIdx.y; // N tile (8 for N=1024)
  const int t = threadIdx.x;
  const int ci = t & 7;
  const int bis = (t >> 3) & 1;
  const int sbr = (t >> 4) & 7;
  const int sbc = (t >> 7) & 7;

  const int n = lc * kTileN + (sbc * 2 + bis) * 8 + ci;
  const int k0 = lr * kTileK + sbr * 8;
  const int ngk = K / block_size;
  const int half_k = K / 2;

  float v[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int k = k0 + i;
    const uint8_t byte = Bq4[(int64_t)n * half_k + (k >> 1)];
    const float nib = static_cast<float>((k & 1) ? (byte >> 4) : (byte & 0xF));
    const int g = k / block_size;
    const float s = __half2float(scales[(int64_t)n * ngk + g]);
    const float z = zeros ? __half2float(zeros[(int64_t)n * ngk + g]) : 8.0f;
    v[i] = (nib - z) * s;
  }

  // B tiles are column-major over (K/64, N/128): tile = lc * l1_rows + lr.
  const int64_t tile = (int64_t)lc * l1_rows + lr;
  const int blk = (sbc * 8 + sbr) * 2 + bis;
  encode_block8(v, dst + tile * kTileBytes + blk * kBlkBytes + ci * 9);
}

// C: one thread per 8-value group; order matches the scalar DecodeC loops.
__global__ void npu_decode_c_kernel(const uint8_t *__restrict__ src,
                                    __half *__restrict__ out, int ldc,
                                    int ntiles) {
  const int64_t g = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int64_t tile = g >> 13; // 8192 groups per 512x128 tile
  const int gi = static_cast<int>(g & 8191);
  const int rt = static_cast<int>(tile / ntiles);
  const int nt = static_cast<int>(tile % ntiles);

  const int rib = gi & 7;
  const int bc = (gi >> 3) & 1;
  const int br = (gi >> 4) & 1;
  const int sc = (gi >> 5) & 7;
  const int sr = gi >> 8;

  const int64_t tile_bytes = (int64_t)512 * kTileN / 8 * 9; // 73728
  const int byte = (((sr * 8 + sc) * 4) + br * 2 + bc) * kBlkBytes + rib * 9;
  const int row = rt * 512 + (sr * 2 + br) * 8 + rib;
  const int col = nt * kTileN + (sc * 2 + bc) * 8;

  const uint8_t *blk = src + tile * tile_bytes + byte;
  const float mult = block_scale(blk[0]);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    out[(int64_t)row * ldc + col + i] = __float2half_rn(
        static_cast<float>(static_cast<int8_t>(blk[1 + i])) * mult);
}

int launch_error() {
  const hipError_t err = hipGetLastError();
  if (err != hipSuccess)
    fprintf(stderr, "npu_staging: launch failed: %s\n", hipGetErrorString(err));
  return err == hipSuccess ? 0 : static_cast<int>(err);
}

} // namespace

extern "C" int hip_npu_pack_a_f16(void *stream, const void *A, int lda, int K,
                                  void *dst) {
  const dim3 grid(K / kTileK, kRowsPerLaunch / kTileM);
  npu_pack_a_f16_kernel<<<grid, 1024, 0, (hipStream_t)stream>>>(
      static_cast<const __half *>(A), lda, K / kTileK,
      static_cast<uint8_t *>(dst));
  return launch_error();
}

extern "C" int hip_npu_pack_b_q4(void *stream, const void *Bq4,
                                 const void *scales_f16, const void *zeros_f16,
                                 int K, int block_size, void *dst) {
  const dim3 grid(K / kTileK, kColsPerSlice / kTileN);
  npu_pack_b_q4_kernel<<<grid, 1024, 0, (hipStream_t)stream>>>(
      static_cast<const uint8_t *>(Bq4),
      static_cast<const __half *>(scales_f16),
      static_cast<const __half *>(zeros_f16), K, block_size, K / kTileK,
      static_cast<uint8_t *>(dst));
  return launch_error();
}

extern "C" int hip_npu_decode_c(void *stream, const void *src, void *out,
                                int ldc, int n_cols) {
  const int64_t groups =
      (int64_t)kRowsPerLaunch * n_cols / 8; // one 4096-row block
  const int block = 256;
  npu_decode_c_kernel<<<static_cast<unsigned>(groups / block), block, 0,
                        (hipStream_t)stream>>>(
      static_cast<const uint8_t *>(src), static_cast<__half *>(out), ldc,
      n_cols / kTileN);
  return launch_error();
}
