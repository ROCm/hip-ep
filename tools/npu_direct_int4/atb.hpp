// ATB (asymmetric-tile-buffering) layout + v8bfp16ebs8 codec for the runtime_k
// NPU GEMM. Scalar port of gufo fork-enhancements src/npu/runtime/
// atb_layout.hpp + runtime.cpp (PackAtbHost / EncodeAAtbRaw / DecodeCAtbRaw),
// the authoritative layout for final_4096xKx1024_128x64x128.
//
// Encoding (AIE2p truncation): each 8-value block -> 9 bytes
//   [shared_exp, m0..m7]  m_i = int8 mantissa of x_i rel. to max f32 exp in
//   block: (mant|implicit, two's-complement) >> 17, then arithmetic >>
//   (shared_exp - exp_i). Decode: value = int8 * 2^(shared_exp-127) / 64.
//
// Tiles: L1 128(M) x 64(K) x 128(N).
//   A: M x K row-major -> tiles row-major; inside: 8x8 grid of 2x1 vertically
//      stacked 8x8 sub-blocks, row-major inside.
//   B: weights W[N][K] -> stream B[k][n] = W[n][k]; tiles COLUMN-major over
//      (K,N); inside: 8x8 grid of 1x2 horizontally stacked sub-blocks,
//      column-major inside.
//   C: one 128x128 tile per AIE core; tile (mt,nt) at stream slot
//      ((mt/4)*npass + nt/8)*32 + (nt%8)*4 + (mt%4), npass = N/1024.
//      Inside: 2x2 super-blocks of 8x8 blocks, row-major inside.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace atb {

constexpr std::uint32_t kTileM = 128;
constexpr std::uint32_t kTileN = 128;
constexpr std::uint32_t kTileK = 64;
constexpr std::uint32_t kTileBytes = kTileM * kTileK / 8 * 9;   // 9216 (A, B)
constexpr std::uint32_t kTileCBytes = kTileM * kTileN / 8 * 9;  // 18432 (C)
constexpr std::uint32_t kBlkBytes = 8 * 9;                      // 72

inline void EncodeBlock8(const float* x, std::uint8_t* out) {
  std::uint32_t exp[8], mant[8], sgn[8], maxExp = 0;
  for (int i = 0; i < 8; ++i) {
    std::uint32_t u;
    std::memcpy(&u, x + i, 4);
    exp[i] = (u >> 23) & 0xFF;
    sgn[i] = u >> 31;
    mant[i] = u & 0x007FFFFF;
    if (exp[i]) mant[i] |= 0x00800000;  // implicit bit explicit
    if (maxExp < exp[i]) maxExp = exp[i];
  }
  out[0] = static_cast<std::uint8_t>(maxExp);
  for (int i = 0; i < 8; ++i) {
    if (exp[i] >= 255) {  // inf/nan -> 0 (matches AVX path)
      out[1 + i] = 0;
      continue;
    }
    const std::uint32_t m = sgn[i] ? (~mant[i] + 1) : mant[i];
    std::int8_t v = static_cast<std::int8_t>(m >> 17);
    if (maxExp - exp[i] >= 32) {
      v = sgn[i] ? static_cast<std::int8_t>(0xFF) : 0;
    } else {
      v = static_cast<std::int8_t>(v >> (maxExp - exp[i]));  // arithmetic
    }
    out[1 + i] = static_cast<std::uint8_t>(v);
  }
}

inline float BlockScale(std::uint8_t e) {
  const float m = e >= 127 ? static_cast<float>(1u << (e - 127))
                           : 1.0f / static_cast<float>(1u << (127 - e));
  return m / 64.0f;
}

inline void DecodeBlock8(const std::uint8_t* in, float* dst) {
  const float mult = BlockScale(in[0]);
  for (int i = 0; i < 8; ++i)
    dst[i] = static_cast<float>(static_cast<std::int8_t>(in[1 + i])) * mult;
}

// M x K row-major activations -> ATB A stream (EncodeAAtbRaw, all rows valid).
inline void PackA(const float* x, std::uint32_t M, std::uint32_t K,
                  std::uint8_t* dst) {
  const std::uint32_t l1_rows = M / kTileM, l1_cols = K / kTileK;
  for (std::uint32_t r = 0; r < l1_rows; ++r)
    for (std::uint32_t c = 0; c < l1_cols; ++c) {
      std::uint8_t* tile = dst + (std::size_t{r} * l1_cols + c) * kTileBytes;
      for (std::uint32_t sbr = 0; sbr < 8; ++sbr)
        for (std::uint32_t sbc = 0; sbc < 8; ++sbc)
          for (std::uint32_t bis = 0; bis < 2; ++bis) {
            std::uint8_t* blk = tile + ((sbr * 8 + sbc) * 2 + bis) * kBlkBytes;
            const std::uint32_t row0 = r * kTileM + sbr * 16 + bis * 8;
            const std::uint32_t col0 = c * kTileK + sbc * 8;
            for (std::uint32_t ri = 0; ri < 8; ++ri)
              EncodeBlock8(x + std::size_t(row0 + ri) * K + col0, blk + ri * 9);
          }
    }
}

// Model weights W[N][K] row-major -> ATB B stream (PackAtbHost).
inline void PackB(const float* W, std::uint32_t N, std::uint32_t K,
                  std::uint8_t* dst) {
  const std::uint32_t l1_rows = K / kTileK, l1_cols = N / kTileN;
  for (std::uint32_t lc = 0; lc < l1_cols; ++lc)
    for (std::uint32_t lr = 0; lr < l1_rows; ++lr) {
      std::uint8_t* tile = dst + (std::size_t{lc} * l1_rows + lr) * kTileBytes;
      for (std::uint32_t sbc = 0; sbc < 8; ++sbc)
        for (std::uint32_t sbr = 0; sbr < 8; ++sbr)
          for (std::uint32_t bis = 0; bis < 2; ++bis) {
            std::uint8_t* blk = tile + ((sbc * 8 + sbr) * 2 + bis) * kBlkBytes;
            const std::uint32_t cbc = sbc * 2 + bis;
            const std::uint32_t row0 = lr * kTileK + sbr * 8;  // k base
            const std::uint32_t col0 = lc * kTileN + cbc * 8;  // n base
            for (std::uint32_t ci = 0; ci < 8; ++ci) {
              float v[8];
              for (std::uint32_t ri = 0; ri < 8; ++ri)
                v[ri] = W[std::size_t(col0 + ci) * K + (row0 + ri)];
              EncodeBlock8(v, blk + ci * 9);
            }
          }
    }
}

// ATB C stream -> M x N row-major floats. runtime_k layout (from the fork's
// NpuDecodeOutputKernel): 512x128 tiles, row-major over (M/512, N/128);
// inside a tile, 2x2 super-blocks of 8x8 blocks (32 super-rows x 8 super-cols).
inline void DecodeC(const std::uint8_t* src, float* y, std::uint32_t M,
                    std::uint32_t N) {
  const std::uint32_t kTileCRows = 4 * kTileM;  // 512
  const std::uint32_t rtiles = M / kTileCRows, ntiles = N / kTileN;
  const std::size_t tile_bytes = std::size_t{kTileCRows} * kTileN / 8 * 9;
  for (std::uint32_t rt = 0; rt < rtiles; ++rt)
    for (std::uint32_t nt = 0; nt < ntiles; ++nt) {
      const std::uint8_t* t = src + (std::size_t{rt} * ntiles + nt) * tile_bytes;
      for (std::uint32_t sr = 0; sr < kTileCRows / 16; ++sr)
        for (std::uint32_t sc = 0; sc < kTileN / 16; ++sc)
          for (std::uint32_t br = 0; br < 2; ++br)
            for (std::uint32_t bc = 0; bc < 2; ++bc) {
              const std::size_t byte =
                  (((sr * (kTileN / 16) + sc) * 4) + br * 2 + bc) * kBlkBytes;
              const std::uint32_t row = rt * kTileCRows + (sr * 2 + br) * 8;
              const std::uint32_t col = nt * kTileN + (sc * 2 + bc) * 8;
              for (std::uint32_t rib = 0; rib < 8; ++rib) {
                float v[8];
                DecodeBlock8(t + byte + rib * 9, v);
                std::memcpy(y + std::size_t(row + rib) * N + col, v,
                            sizeof(v));
              }
            }
    }
}

}  // namespace atb
