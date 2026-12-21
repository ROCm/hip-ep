/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// The GGML Q8_0 and Q4_K block layouts and the Q4_K scale/min unpacking follow
// ggml-common.h and ggml-quants.c in llama.cpp. llama.cpp is Copyright (c)
// 2023-2026 The ggml authors and is distributed under the MIT License; see
// lib/Runtime/Kernels/licenses/llama.cpp/LICENSE.

/* Per-block arithmetic shared by the GGML -> MatMulNBits converters
 * (matmul_nbits_prepack_kernel.hip) and the Q4_K affine consumer
 * (matmul_nbits_affine_kernel.hip). Every helper is usable on the host too, so
 * the CPU tests exercise the same block code the kernels run; only the
 * indexing around it differs. Private to the prepared-weight adapter. */

#ifndef HIP_MATMUL_NBITS_GGML_FORMATS_H
#define HIP_MATMUL_NBITS_GGML_FORMATS_H

#include <stdint.h>
#include <string.h>

#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define GGML_PREP_HD __host__ __device__ __forceinline__
#else
#define GGML_PREP_HD inline
#endif

namespace ggml_prep {

constexpr int kQ8_0BlockElems = 32;
constexpr int kQ8_0BlockBytes = 34;
constexpr int kQ4_KBlockElems = 256;
constexpr int kQ4_KBlockBytes = 144;
constexpr int kQ4_KHeaderBytes = 16;  // d, dmin, scales[12]
constexpr int kQ4_KGroups = 8;        // 32-weight subgroups per superblock
constexpr int kQ4_KChunks = kQ4_KBlockBytes / 16;  // 9 x 16 bytes
static_assert(kQ4_KBlockBytes % 16 == 0, "Q4_K superblock is 9 x 16 bytes");
// MatMulNBits default zero point of bits=4 and bits=8.
constexpr int kU4DefaultZero = 8;
constexpr uint32_t kQ8SignFlip = 0x80808080u;

/* v_perm_b32: byte k of the result is byte sel[k] of {hi, lo} (lo = bytes
 * 0..3, hi = bytes 4..7). Only selector bytes 0..7 are used here. */
GGML_PREP_HD uint32_t perm_b32(uint32_t hi, uint32_t lo, uint32_t sel) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_perm(hi, lo, sel);
#else
  const uint64_t both = (uint64_t(hi) << 32) | lo;
  uint32_t out = 0;
  for (int k = 0; k < 4; ++k) {
    const uint32_t s = (sel >> (8 * k)) & 0xFFu;
    out |= uint32_t((both >> (8 * (s & 7u))) & 0xFFu) << (8 * k);
  }
  return out;
#endif
}

constexpr uint32_t kSelShift2 = 0x05040302u;    // ({hi, lo} >> 16)
constexpr uint32_t kSelEvenBytes = 0x06040200u; // lo.b0 lo.b2 hi.b0 hi.b2
constexpr uint32_t kSelOddBytes = 0x07050301u;  // lo.b1 lo.b3 hi.b1 hi.b3
constexpr uint32_t kLowNibbles = 0x0F0F0F0Fu;
constexpr uint32_t kHighNibbles = 0xF0F0F0F0u;

// The dword starting 2 bytes into `lo`.
GGML_PREP_HD uint32_t shift2(uint32_t hi, uint32_t lo) {
  return perm_b32(hi, lo, kSelShift2);
}

struct Dwords4 {
  uint32_t x, y, z, w;
};

/* 16 code bytes q[0..15] (dwords q0..q3) holding 4-bit codes in both nibbles.
 * Returns the low nibbles as 8 bytes of adjacent-K pairs (out byte i = low
 * nibble of q[2i] | low nibble of q[2i+1] << 4) in .x/.y and the high nibbles
 * paired the same way in .z/.w: the MatMulNBits bits=4 byte order. Q4_0's 16
 * bytes are one group (low = weights 0..15, high = 16..31); Q4_K's are half of
 * two groups (low -> group 2j, high -> group 2j+1). */
GGML_PREP_HD Dwords4 nibbles_to_u4(uint32_t q0, uint32_t q1, uint32_t q2,
                                   uint32_t q3) {
  const uint32_t e01 = perm_b32(q1, q0, kSelEvenBytes);
  const uint32_t o01 = perm_b32(q1, q0, kSelOddBytes);
  const uint32_t e23 = perm_b32(q3, q2, kSelEvenBytes);
  const uint32_t o23 = perm_b32(q3, q2, kSelOddBytes);
  Dwords4 out;
  out.x = (e01 & kLowNibbles) | ((o01 & kLowNibbles) << 4);
  out.y = (e23 & kLowNibbles) | ((o23 & kLowNibbles) << 4);
  out.z = ((e01 >> 4) & kLowNibbles) | (o01 & kHighNibbles);
  out.w = ((e23 >> 4) & kLowNibbles) | (o23 & kHighNibbles);
  return out;
}

/* ---- Q8_0 -> bits=8 block code (dwords in memory order) ----------------- */

/* A dword-aligned pair of Q8_0 blocks, w[0..16] (68 bytes): writes the 64
 * bytes of B (out[0..15], codes + 128) and returns d0 | d1 << 16. Block 0's
 * codes start 2 bytes into the pair (realigned), block 1's are w[9..16]. */
GGML_PREP_HD uint32_t q8_0_pair_to_u8(const uint32_t* w, uint32_t* out) {
#if defined(__HIPCC__)
#pragma unroll
#endif
  for (int i = 0; i < 8; ++i)
    out[i] = shift2(w[i + 1], w[i]) ^ kQ8SignFlip;
#if defined(__HIPCC__)
#pragma unroll
#endif
  for (int i = 0; i < 8; ++i)
    out[8 + i] = w[9 + i] ^ kQ8SignFlip;
  return (w[0] & 0xFFFFu) | (w[8] & 0xFFFF0000u);
}

/* A lone block starting at 2 mod 4: d read apart, its codes q[0..7] dword
 * aligned. */
GGML_PREP_HD void q8_0_odd_block_to_u8(const uint32_t* q, uint32_t* out) {
#if defined(__HIPCC__)
#pragma unroll
#endif
  for (int i = 0; i < 8; ++i)
    out[i] = q[i] ^ kQ8SignFlip;
}

/* A lone block starting at 0 mod 4: w[0..7] are its first 32 bytes and `tail`
 * its last two (codes 30, 31) in the low half. Returns d. */
GGML_PREP_HD uint16_t q8_0_even_block_to_u8(const uint32_t* w, uint32_t tail,
                                           uint32_t* out) {
#if defined(__HIPCC__)
#pragma unroll
#endif
  for (int i = 0; i < 7; ++i)
    out[i] = shift2(w[i + 1], w[i]) ^ kQ8SignFlip;
  out[7] = shift2(tail, w[7]) ^ kQ8SignFlip;
  return static_cast<uint16_t>(w[0] & 0xFFFFu);
}

/* ---- Q4_K -> bits=4 chunk code ------------------------------------------ */

/* Where qs chunk `part` (1..8, qs bytes 16 (part-1) .. +15) of a superblock
 * goes in its 128 bytes of B: the low-nibble half (8 bytes of group 2j) at the
 * returned offset, the high-nibble half (group 2j + 1) 16 bytes later. */
GGML_PREP_HD uint32_t q4k_chunk_b_offset(uint32_t part) {
  const uint32_t h = part - 1;
  return 32u * (h >> 1) + 8u * (h & 1u);
}

/* IEEE binary16 bits -> float, exact (zero, subnormal, inf, NaN kept). */
GGML_PREP_HD float half_bits_to_float(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
  return static_cast<float>(__builtin_bit_cast(_Float16, h));
#else
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t man = h & 0x3FFu;
  uint32_t bits;
  if (exp == 0x1Fu) {
    bits = sign | 0x7F800000u | (man << 13);
  } else if (exp != 0) {
    bits = sign | ((exp + 112u) << 23) | (man << 13);
  } else if (man == 0) {
    bits = sign;
  } else {  // subnormal: normalize
    int e = -1;
    do {
      man <<= 1;
      ++e;
    } while ((man & 0x400u) == 0);
    bits = sign | (uint32_t(112 - e) << 23) | ((man & 0x3FFu) << 13);
  }
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
#endif
}

/* float -> IEEE binary16 bits, round to nearest even (overflow -> inf, NaN
 * stays NaN): the conversion __float2half and v_cvt_f16_f32 perform. */
GGML_PREP_HD uint16_t float_to_half_bits_rn(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_bit_cast(uint16_t, static_cast<_Float16>(f));
#else
  uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
  const uint16_t sign = uint16_t((x >> 16) & 0x8000u);
  const uint32_t absx = x & 0x7FFFFFFFu;
  if (absx >= 0x7F800000u)  // inf or NaN (NaN keeps a quiet payload bit)
    return uint16_t(sign | 0x7C00u |
                    (absx > 0x7F800000u ? (0x200u | ((absx >> 13) & 0x3FFu))
                                        : 0u));
  if (absx >= 0x477FF000u)  // rounds to >= 65520 -> inf
    return uint16_t(sign | 0x7C00u);
  if (absx >= 0x38800000u) {  // normal binary16
    const uint32_t mant = absx & 0x7FFFFFu;
    const uint32_t exp = (absx >> 23) - 112u;
    uint32_t h = (exp << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u)))
      ++h;  // may carry into the exponent, which is the correct result
    return uint16_t(sign | h);
  }
  // subnormal binary16 or zero: value = absx as real / 2^-24 units
  const uint32_t exp = absx >> 23;
  if (exp < 102u)  // < 2^-25: rounds to zero (2^-25 exactly ties to even 0)
    return sign;
  const uint32_t mant = (absx & 0x7FFFFFu) | 0x800000u;
  const uint32_t shift = 126u - exp;  // 14..24
  uint32_t h = mant >> shift;
  const uint32_t rem = mant & ((1u << shift) - 1u);
  const uint32_t half = 1u << (shift - 1u);
  if (rem > half || (rem == half && (h & 1u)))
    ++h;
  return uint16_t(sign | h);
#endif
}

/* get_scale_min_k4 (ggml-quants.c): subgroup g's 6-bit scale and min codes. */
GGML_PREP_HD void q4k_scale_min(int g, const uint8_t* q, uint32_t* sc,
                                uint32_t* mn) {
  if (g < 4) {
    *sc = q[g] & 63u;
    *mn = q[g + 4] & 63u;
  } else {
    *sc = (q[g + 4] & 0xFu) | ((q[g - 4] >> 6) << 4);
    *mn = (q[g + 4] >> 4) | ((q[g] >> 6) << 4);
  }
}

/* get_scale_min_k4 for a run-time subgroup g, from the header's scale
 * dwords w1 = scales[0..3], w2 = scales[4..7], w3 = scales[8..11] with
 * shifts instead of an indexed byte array (which a GPU would put in scratch
 * memory): byte g & 3 of each dword holds what subgroup g needs. */
GGML_PREP_HD void q4k_scale_min_words(uint32_t g, uint32_t w1, uint32_t w2,
                                      uint32_t w3, uint32_t* sc,
                                      uint32_t* mn) {
  const uint32_t shift = 8u * (g & 3u);
  const uint32_t b1 = (w1 >> shift) & 0xFFu;  // scales[g & 3]
  const uint32_t b2 = (w2 >> shift) & 0xFFu;  // scales[4 + (g & 3)]
  const uint32_t b3 = (w3 >> shift) & 0xFFu;  // scales[8 + (g & 3)]
  if (g < 4) {
    *sc = b1 & 63u;
    *mn = b2 & 63u;
  } else {
    *sc = (b3 & 0xFu) | ((b1 >> 6) << 4);
    *mn = (b3 >> 4) | ((b2 >> 6) << 4);
  }
}

/* The Q4_K header as four dwords (d | dmin << 16, scales[0..3], [4..7],
 * [8..11]) unpacked to 8 (sc, mn) code pairs, from registers. */
struct Q4KHeader {
  uint16_t d, dmin;
  uint8_t scales[12];
};

GGML_PREP_HD Q4KHeader q4k_header(uint32_t w0, uint32_t w1, uint32_t w2,
                                  uint32_t w3) {
  Q4KHeader h;
  h.d = uint16_t(w0 & 0xFFFFu);
  h.dmin = uint16_t(w0 >> 16);
  const uint32_t s[3] = {w1, w2, w3};
  for (int i = 0; i < 12; ++i)
    h.scales[i] = uint8_t(s[i >> 2] >> (8 * (i & 3)));
  return h;
}

/* The MatMulNBits scale of subgroup g: FP16 RN of the exact fp32 d * sc. The
 * converter and the affine consumer must use this same rule. */
GGML_PREP_HD uint16_t q4k_s16_bits(uint16_t d_bits, uint32_t sc) {
  return float_to_half_bits_rn(half_bits_to_float(d_bits) *
                               static_cast<float>(sc));
}

/* The header chunk w[0..3] -> the 8 FP16 scales of its superblock, two per
 * dword in group order (one 16-byte store). */
GGML_PREP_HD void q4k_header_to_scales(const uint32_t* w, uint32_t* out) {
  const uint16_t d = static_cast<uint16_t>(w[0] & 0xFFFFu);
#if defined(__HIPCC__)
#pragma unroll
#endif
  for (int i = 0; i < 4; ++i) {
    uint32_t sc0, sc1, mn;
    q4k_scale_min_words(2u * i, w[1], w[2], w[3], &sc0, &mn);
    q4k_scale_min_words(2u * i + 1u, w[1], w[2], w[3], &sc1, &mn);
    out[i] = uint32_t(q4k_s16_bits(d, sc0)) |
             (uint32_t(q4k_s16_bits(d, sc1)) << 16);
  }
}

/* Subgroup g's affine terms: s16 the FP16 scale the main product uses (as
 * float), c = O + 8 * s16 with O = -(dmin * mn) the source offset, so that
 * S16*q + O == S16*(q - 8) + c. */
struct Q4KGroupAffine {
  float s16;
  float c;
};

GGML_PREP_HD Q4KGroupAffine q4k_group_affine(const Q4KHeader& h, int g) {
  uint32_t sc, mn;
  q4k_scale_min(g, h.scales, &sc, &mn);
  Q4KGroupAffine a;
  a.s16 = half_bits_to_float(q4k_s16_bits(h.d, sc));
  const float o = -(half_bits_to_float(h.dmin) * static_cast<float>(mn));
  a.c = o + static_cast<float>(kU4DefaultZero) * a.s16;
  return a;
}

/* The source weight (dequantize_row_q4_K order: d1 = d*sc, m1 = dmin*mn,
 * d1*q - m1, all fp32). Used by the exact fallback of rows whose FP16 scale is
 * not finite, and by the CPU tests. */
GGML_PREP_HD float q4k_source_weight(const Q4KHeader& h, int g, uint32_t q) {
  uint32_t sc, mn;
  q4k_scale_min(g, h.scales, &sc, &mn);
  const float d1 = half_bits_to_float(h.d) * static_cast<float>(sc);
  const float m1 = half_bits_to_float(h.dmin) * static_cast<float>(mn);
  return d1 * static_cast<float>(q) - m1;
}

GGML_PREP_HD bool is_finite_float(float f) {
#if defined(__HIP_DEVICE_COMPILE__)
  const uint32_t x = __builtin_bit_cast(uint32_t, f);
#else
  uint32_t x;
  std::memcpy(&x, &f, sizeof(x));
#endif
  return (x & 0x7F800000u) != 0x7F800000u;
}

}  // namespace ggml_prep

#endif  // HIP_MATMUL_NBITS_GGML_FORMATS_H
