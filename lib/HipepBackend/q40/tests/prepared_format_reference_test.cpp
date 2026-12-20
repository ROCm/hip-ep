/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// CPU checks of the GGML Q8_0 / Q4_K -> MatMulNBits preparation and of the
// Q4_K affine consumer's algebra. No HIP device is used: the converters' and
// consumer's block code (matmul_nbits_ggml_formats.h) runs on the host inside
// an emulation of the kernels' workgroup/lane indexing, and every output is
// compared with an independent statement of the format: the GGML dequantizers
// (linked from the pinned llama.cpp ggml-quants.c when
// HIPEP_HAVE_GGML_REFERENCE is defined, else a transcription of them) and a
// direct byte-level layout specification. Not a GPU correctness or
// performance test.

#include "matmul_nbits_ggml_formats.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

using namespace ggml_prep;

#ifdef HIPEP_HAVE_GGML_REFERENCE
extern "C" {
void dequantize_row_q8_0(const void *x, float *y, int64_t k);
void dequantize_row_q4_K(const void *x, float *y, int64_t k);
void quantize_row_q4_K_ref(const float *x, void *y, int64_t k);
// ggml-quants.c references these from paths the tests never take.
void ggml_abort(const char *, int, const char *, ...) { std::abort(); }
size_t ggml_row_size(int, int64_t) { std::abort(); }
const char *ggml_type_name(int) { return "?"; }
size_t ggml_type_size(int) { std::abort(); }
}
#endif

static int failures = 0;
static uint64_t checks = 0;
#define CHECK(cond, ...)                                                       \
  do {                                                                         \
    ++checks;                                                                  \
    if (!(cond)) {                                                             \
      if (++failures <= 20) {                                                  \
        std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);              \
        std::fprintf(stderr, __VA_ARGS__);                                     \
        std::fputc('\n', stderr);                                              \
      }                                                                        \
    }                                                                          \
  } while (0)

static uint32_t load32(const uint8_t *p) {
  uint32_t v;
  std::memcpy(&v, p, 4);
  return v;
}
static uint16_t load16(const uint8_t *p) {
  uint16_t v;
  std::memcpy(&v, p, 2);
  return v;
}
static void store32(uint8_t *p, uint32_t v) { std::memcpy(p, &v, 4); }
static void store16(uint8_t *p, uint16_t v) { std::memcpy(p, &v, 2); }
static bool same_bits(float a, float b) {
  return std::memcmp(&a, &b, 4) == 0 || (std::isnan(a) && std::isnan(b));
}

// ---- transcribed GGML reference (ggml-quants.c 039ac20 l.556, 889, 1539) ---
static void ref_dequant_q8_0(const uint8_t *x, float *y, int64_t k) {
  for (int64_t i = 0; i < k / 32; ++i) {
    const float d = half_bits_to_float(load16(x + 34 * i));
    for (int j = 0; j < 32; ++j)
      y[32 * i + j] = int8_t(x[34 * i + 2 + j]) * d;
  }
}
static void ref_get_scale_min_k4(int j, const uint8_t *q, uint8_t *d,
                                 uint8_t *m) {
  if (j < 4) {
    *d = q[j] & 63;
    *m = q[j + 4] & 63;
  } else {
    *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
    *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
  }
}
static void ref_dequant_q4_K(const uint8_t *x, float *y, int64_t k) {
  for (int64_t i = 0; i < k / 256; ++i) {
    const uint8_t *blk = x + 144 * i;
    const uint8_t *q = blk + 16;
    const float d = half_bits_to_float(load16(blk));
    const float min = half_bits_to_float(load16(blk + 2));
    int is = 0;
    uint8_t sc, m;
    for (int j = 0; j < 256; j += 64) {
      ref_get_scale_min_k4(is + 0, blk + 4, &sc, &m);
      const float d1 = d * sc, m1 = min * m;
      ref_get_scale_min_k4(is + 1, blk + 4, &sc, &m);
      const float d2 = d * sc, m2 = min * m;
      for (int l = 0; l < 32; ++l)
        *y++ = d1 * (q[l] & 0xF) - m1;
      for (int l = 0; l < 32; ++l)
        *y++ = d2 * (q[l] >> 4) - m2;
      q += 32;
      is += 2;
    }
  }
}
static void dequant_q8_0(const uint8_t *x, float *y, int64_t k) {
  ref_dequant_q8_0(x, y, k);
#ifdef HIPEP_HAVE_GGML_REFERENCE
  std::vector<float> g(k);
  dequantize_row_q8_0(x, g.data(), k);
  for (int64_t i = 0; i < k; ++i)
    CHECK(same_bits(g[i], y[i]), "transcribed q8_0 != ggml at %lld",
          (long long)i);
#endif
}
static void dequant_q4_K(const uint8_t *x, float *y, int64_t k) {
  ref_dequant_q4_K(x, y, k);
#ifdef HIPEP_HAVE_GGML_REFERENCE
  std::vector<float> g(k);
  dequantize_row_q4_K(x, g.data(), k);
  for (int64_t i = 0; i < k; ++i)
    CHECK(same_bits(g[i], y[i]), "transcribed q4_K != ggml at %lld",
          (long long)i);
#endif
}

// ---- FP16 conversions -----------------------------------------------------
static void test_fp16() {
  for (uint32_t h = 0; h < 65536; ++h) {
    const float f = half_bits_to_float(uint16_t(h));
    const uint16_t back = float_to_half_bits_rn(f);
    const bool nan = ((h & 0x7C00u) == 0x7C00u) && (h & 0x3FFu);
    CHECK(nan ? ((back & 0x7C00u) == 0x7C00u && (back & 0x3FFu)) : back == h,
          "half roundtrip %04x -> %04x", h, back);
#if defined(__FLT16_MAX__)
    _Float16 hh;
    const uint16_t hb = uint16_t(h);
    std::memcpy(&hh, &hb, 2);
    const float hw = float(hh);
    CHECK(same_bits(hw, f), "half %04x decode", h);
#endif
  }
#if defined(__FLT16_MAX__)
  // Floats against the compiler's binary16 conversion (RN-even): a stride
  // over all floats plus every value whose 13 dropped mantissa bits are at
  // or next to a rounding tie, for every sign/exponent/kept mantissa. With
  // HIPEP_FP16_EXHAUSTIVE all 2^32 floats (threads, slow with soft binary16).
  auto agree = [](uint32_t bits) {
    float f;
    std::memcpy(&f, &bits, 4);
    const uint16_t ours = float_to_half_bits_rn(f);
    if (std::isnan(f))
      return (ours & 0x7C00u) == 0x7C00u && (ours & 0x3FFu) != 0;
    const _Float16 hw = static_cast<_Float16>(f);
    uint16_t hb;
    std::memcpy(&hb, &hw, 2);
    return ours == hb;
  };
  uint64_t mismatches = 0, tested = 0;
#ifdef HIPEP_FP16_EXHAUSTIVE
  {
    const unsigned threads = 12;
    std::vector<uint64_t> bad(threads, 0);
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t)
      pool.emplace_back([&, t] {
        for (uint64_t x = t; x <= 0xFFFFFFFFull; x += threads)
          bad[t] += !agree(uint32_t(x));
      });
    for (auto &th : pool)
      th.join();
    for (uint64_t b : bad)
      mismatches += b;
    tested = 1ull << 32;
  }
#else
  for (uint64_t x = 0; x <= 0xFFFFFFFFull; x += 97, ++tested)
    mismatches += !agree(uint32_t(x));
  for (uint32_t hi = 0; hi < (1u << 19); ++hi)
    for (uint32_t lo : {0x0FFFu, 0x1000u, 0x1001u, 0x0000u, 0x1FFFu}) {
      mismatches += !agree((hi << 13) | lo);
      ++tested;
    }
#endif
  CHECK(mismatches == 0, "float->half mismatches %llu",
        (unsigned long long)mismatches);
  std::printf("fp16: 65536 halves + %llu floats vs _Float16 RN-even, "
              "mismatches %llu\n",
              (unsigned long long)tested, (unsigned long long)mismatches);
#else
  std::printf("fp16: 65536 halves (no _Float16 in this compiler)\n");
#endif
}

// get_scale_min_k4 by shifts vs the byte-array form, every byte triple.
static void test_scale_min_words() {
  uint8_t q[12];
  for (int g = 0; g < 8; ++g) {
    const int s = g & 3;
    for (uint32_t t = 0; t < (1u << 24); ++t) {
      std::memset(q, 0, sizeof(q));
      q[s] = uint8_t(t);
      q[4 + s] = uint8_t(t >> 8);
      q[8 + s] = uint8_t(t >> 16);
      uint8_t rd, rm;
      ref_get_scale_min_k4(g, q, &rd, &rm);
      uint32_t sc, mn, sc2, mn2;
      q4k_scale_min(g, q, &sc, &mn);
      q4k_scale_min_words(uint32_t(g), load32(q), load32(q + 4), load32(q + 8),
                          &sc2, &mn2);
      if (sc != rd || mn != rm || sc2 != rd || mn2 != rm) {
        CHECK(false, "scale_min g=%d t=%06x", g, t);
        return;
      }
    }
  }
  checks += 8ull << 24;
  std::printf("q4_K scale/min unpack: 8 x 2^24 byte triples\n");
}

// ---- a host buffer with guard bytes and a chosen base misalignment --------
struct Guarded {
  std::vector<uint8_t> raw;
  size_t offset, bytes;
  static constexpr size_t kGuard = 64;
  Guarded(size_t n, size_t misalign, uint8_t fill = 0xCD)
      : raw(n + 2 * kGuard + 16, fill), offset(kGuard + misalign), bytes(n) {
    // Base 16-byte aligned in the vector, then misaligned as asked.
    const uintptr_t p = reinterpret_cast<uintptr_t>(raw.data()) + kGuard;
    offset = kGuard + ((16 - (p & 15)) & 15) + misalign;
  }
  uint8_t *data() { return raw.data() + offset; }
  bool guards_intact(uint8_t fill = 0xCD) const {
    for (size_t i = 0; i < offset; ++i)
      if (raw[i] != fill)
        return false;
    for (size_t i = offset + bytes; i < raw.size(); ++i)
      if (raw[i] != fill)
        return false;
    return true;
  }
};

// ---- Q8_0: emulation of ggml_q8_0_to_matmul_nbits_u8_kernel ---------------
constexpr int kThreads = 256;
static void emulate_q8_0(const uint8_t *src, uint8_t *b, uint8_t *scales,
                         uint64_t num_blocks) {
  const uint64_t head = (reinterpret_cast<uintptr_t>(src) & 2u) ? 1 : 0;
  const uint64_t pairs = (num_blocks - head) / 2;
  const uint64_t per_wg = kThreads * 2;
  uint64_t grid = (pairs + per_wg - 1) / per_wg;
  if (grid == 0)
    grid = 1;
  const bool pair_aligned =
      ((reinterpret_cast<uintptr_t>(scales) / 2 + head) & 1u) == 0;
  (void)pair_aligned; // only selects the store instruction
  for (uint64_t wg = 0; wg < grid; ++wg) {
    const uint64_t first_pair = wg * per_wg;
    const uint64_t remaining = pairs - first_pair;
    if (remaining != 0) {
      const uint64_t first_block = head + 2 * first_pair;
      const uint8_t *tsrc = src + first_block * 34;
      uint8_t *tb = b + first_block * 32;
      uint8_t *ts = scales + first_block * 2;
      const uint32_t valid =
          remaining >= per_wg ? uint32_t(per_wg) : uint32_t(remaining);
      for (uint32_t lane = 0; lane < kThreads; ++lane)
        for (int r = 0; r < 2; ++r) {
          const uint32_t idx = lane + r * kThreads;
          if (idx >= valid)
            continue;
          const uint8_t *p = tsrc + idx * 68;
          CHECK((reinterpret_cast<uintptr_t>(p) & 3) == 0,
                "pair not dword aligned");
          uint32_t w[17], o[16];
          for (int i = 0; i < 17; ++i)
            w[i] = load32(p + 4 * i);
          const uint32_t d01 = q8_0_pair_to_u8(w, o);
          for (int i = 0; i < 16; ++i)
            store32(tb + idx * 64 + 4 * i, o[i]);
          store16(ts + 4 * idx, uint16_t(d01));
          store16(ts + 4 * idx + 2, uint16_t(d01 >> 16));
        }
    }
    if (remaining <= per_wg) {
      if (head) {
        uint32_t q[8], o[8];
        for (int i = 0; i < 8; ++i)
          q[i] = load32(src + 2 + 4 * i);
        q8_0_odd_block_to_u8(q, o);
        for (int i = 0; i < 8; ++i)
          store32(b + 4 * i, o[i]);
        store16(scales, load16(src));
      }
      if ((num_blocks - head) & 1) {
        const uint64_t last = num_blocks - 1;
        const uint8_t *p = src + last * 34;
        CHECK((reinterpret_cast<uintptr_t>(p) & 3) == 0, "tail misaligned");
        uint32_t w[8], o[8];
        for (int i = 0; i < 8; ++i)
          w[i] = load32(p + 4 * i);
        const uint16_t d = q8_0_even_block_to_u8(w, load16(p + 32), o);
        for (int i = 0; i < 8; ++i)
          store32(b + last * 32 + 4 * i, o[i]);
        store16(scales + last * 2, d);
      }
    }
  }
}

static const uint16_t kSpecialHalves[] = {
    0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x3C00, 0xBC00, 0x7BFF,
    0xFBFF, 0x7C00, 0xFC00, 0x7E00, 0x2E66, 0x1234, 0xA1B2, 0x5BFF};

static void test_q8_0(int64_t n, int64_t k, size_t misalign, uint32_t seed) {
  std::mt19937 rng(seed);
  const uint64_t blocks = uint64_t(n) * (k / 32);
  Guarded src(blocks * 34, misalign, 0x5A), b(n * k, 0), s(blocks * 2, 0);
  std::fill(b.raw.begin(), b.raw.end(), 0xCD);
  std::fill(s.raw.begin(), s.raw.end(), 0xCD);
  for (uint64_t i = 0; i < blocks; ++i) {
    const uint16_t d = (i < 16) ? kSpecialHalves[i]
                                : uint16_t(rng() & 0xFFFF & ~0x7C00u) | 0x1000;
    store16(src.data() + 34 * i, d);
    for (int j = 0; j < 32; ++j) // every code over each 8 blocks
      src.data()[34 * i + 2 + j] = uint8_t(32 * (i & 7) + j);
  }
  const std::vector<uint8_t> before(src.raw);
  emulate_q8_0(src.data(), b.data(), s.data(), blocks);
  CHECK(src.raw == before, "q8_0 source modified");
  CHECK(b.guards_intact() && s.guards_intact(), "q8_0 output guards");
  std::vector<float> ref(k), got(k);
  for (int64_t row = 0; row < n; ++row) {
    dequant_q8_0(src.data() + row * (k / 32) * 34, ref.data(), k);
    for (int64_t kk = 0; kk < k; ++kk) {
      const uint64_t blk = row * (k / 32) + kk / 32;
      const uint8_t code = b.data()[row * k + kk];
      const int8_t q = int8_t(src.data()[34 * blk + 2 + kk % 32]);
      CHECK(code == uint8_t(q + 128), "q8 code n=%lld k=%lld", (long long)row,
            (long long)kk);
      const uint16_t sb = load16(s.data() + 2 * blk);
      CHECK(sb == load16(src.data() + 34 * blk), "q8 scale bits");
      // MatMulNBits bits=8 default zero point 128.
      const float w = half_bits_to_float(sb) * float(int(code) - 128);
      CHECK(same_bits(w, ref[kk]), "q8 weight n=%lld k=%lld %g vs %g",
            (long long)row, (long long)kk, w, ref[kk]);
    }
  }
}

// ---- Q4_K: emulation of ggml_q4_k_to_matmul_nbits_u4_kernel ---------------
static void emulate_q4_k(const uint8_t *src, uint8_t *b, uint8_t *scales,
                         uint8_t *affine, uint64_t num_blocks) {
  const uint64_t chunks = num_blocks * 9;
  const uint64_t per_wg = kThreads * 2;
  const uint64_t grid = (chunks + per_wg - 1) / per_wg;
  for (uint64_t wg = 0; wg < grid; ++wg) {
    const uint64_t first = wg * per_wg;
    const uint64_t remaining = chunks - first;
    const uint32_t valid =
        remaining >= per_wg ? uint32_t(per_wg) : uint32_t(remaining);
    const uint64_t first_sb = first / 9;
    const uint32_t first_part = uint32_t(first - first_sb * 9);
    const uint8_t *tsrc = src + first * 16;
    for (uint32_t lane = 0; lane < kThreads; ++lane)
      for (int r = 0; r < 2; ++r) {
        const uint32_t idx = lane + r * kThreads;
        if (idx >= valid)
          continue;
        const uint8_t *p = tsrc + idx * 16;
        CHECK((reinterpret_cast<uintptr_t>(p) & 3) == 0, "chunk misaligned");
        uint32_t v[4];
        for (int i = 0; i < 4; ++i)
          v[i] = load32(p + 4 * i);
        const uint32_t rel = first_part + idx;
        const uint32_t local_sb = rel / 9, part = rel - local_sb * 9;
        const uint64_t sb = first_sb + local_sb;
        if (part == 0) {
          uint32_t sc[4];
          q4k_header_to_scales(v, sc);
          for (int i = 0; i < 4; ++i) {
            store32(affine + sb * 16 + 4 * i, v[i]);
            store32(scales + sb * 16 + 4 * i, sc[i]);
          }
        } else {
          const Dwords4 u = nibbles_to_u4(v[0], v[1], v[2], v[3]);
          uint8_t *q = b + sb * 128 + q4k_chunk_b_offset(part);
          store32(q, u.x);
          store32(q + 4, u.y);
          store32(q + 16, u.z);
          store32(q + 20, u.w);
        }
      }
  }
}

// The code of weight (group g, k) of superblock `blk` by the GGML layout.
static uint32_t q4k_source_code(const uint8_t *blk, int g, int kk) {
  const uint8_t byte = blk[16 + 32 * (g / 2) + kk];
  return (g & 1) ? byte >> 4 : byte & 0xFu;
}
// The same code by the MatMulNBits bits=4 layout.
static uint32_t u4_code(const uint8_t *b, uint64_t group, int kk) {
  const uint8_t byte = b[group * 16 + kk / 2];
  return (kk & 1) ? byte >> 4 : byte & 0xFu;
}

struct Q4KStats {
  double max_weight_err_over_bound = 0;
  uint64_t nonfinite_s16_groups = 0, zero_s_nonzero_o = 0;
};

static void fill_q4k_header(uint8_t *blk, std::mt19937 &rng, uint64_t i) {
  // Special d/dmin pairs first, then random finite ones; scale bytes random.
  static const uint16_t kD[] = {0x0000, 0x2E66, 0xAE66, 0x0001, 0x03FF,
                                0x7BFF, 0x6400, 0x1400, 0x3C00, 0x0400};
  static const uint16_t kDmin[] = {0x3C00, 0x0000, 0x2E66, 0xAE66, 0x0001,
                                   0x7BFF, 0x2000, 0x1400, 0x8000, 0x0400};
  uint16_t d, dmin;
  if (i < 10) {
    d = kD[i];
    dmin = kDmin[i];
  } else {
    d = uint16_t(0x0400 + rng() % 0x3000) | uint16_t((rng() & 1) << 15);
    dmin = uint16_t(0x0400 + rng() % 0x3000) | uint16_t((rng() & 1) << 15);
  }
  store16(blk, d);
  store16(blk + 2, dmin);
  for (int j = 0; j < 12; ++j)
    blk[4 + j] = uint8_t(rng());
  for (int j = 0; j < 128; ++j)
    blk[16 + j] = uint8_t(rng() + j); // all nibble pairs over a few blocks
}

static void test_q4_k(int64_t n, int64_t k, uint32_t seed, Q4KStats &st,
                      const std::vector<uint8_t> *given = nullptr) {
  std::mt19937 rng(seed);
  const uint64_t blocks = uint64_t(n) * (k / 256);
  Guarded src(blocks * 144, 0, 0x5A), b(n * k / 2, 0), s(n * k / 16, 0),
      a(blocks * 16, 0);
  for (Guarded *g : {&b, &s, &a})
    std::fill(g->raw.begin(), g->raw.end(), 0xCD);
  if (given)
    std::memcpy(src.data(), given->data(), blocks * 144);
  else
    for (uint64_t i = 0; i < blocks; ++i)
      fill_q4k_header(src.data() + 144 * i, rng, i);
  const std::vector<uint8_t> before(src.raw);
  emulate_q4_k(src.data(), b.data(), s.data(), a.data(), blocks);
  CHECK(src.raw == before, "q4_K source modified");
  CHECK(b.guards_intact() && s.guards_intact() && a.guards_intact(),
        "q4_K output guards");
  std::vector<float> ref(k);
  for (int64_t row = 0; row < n; ++row) {
    dequant_q4_K(src.data() + row * (k / 256) * 144, ref.data(), k);
    for (int64_t sbk = 0; sbk < k / 256; ++sbk) {
      const uint64_t blk_index = row * (k / 256) + sbk;
      const uint8_t *blk = src.data() + 144 * blk_index;
      CHECK(std::memcmp(a.data() + 16 * blk_index, blk, 16) == 0,
            "record != header");
      const Q4KHeader h = q4k_header(load32(blk), load32(blk + 4),
                                     load32(blk + 8), load32(blk + 12));
      for (int g = 0; g < 8; ++g) {
        uint8_t sc, mn;
        ref_get_scale_min_k4(g, blk + 4, &sc, &mn);
        const float S = half_bits_to_float(load16(blk)) * float(sc);
        const float O = -(half_bits_to_float(load16(blk + 2)) * float(mn));
        const uint16_t s16 = load16(s.data() + 2 * (blk_index * 8 + g));
        CHECK(s16 == float_to_half_bits_rn(S), "S16 rule g=%d", g);
        const Q4KGroupAffine ga = q4k_group_affine(h, g);
        CHECK(same_bits(ga.s16, half_bits_to_float(s16)), "affine s16");
        CHECK(same_bits(ga.c, O + 8.f * half_bits_to_float(s16)), "affine c");
        if (!is_finite_float(ga.s16)) {
          ++st.nonfinite_s16_groups;
          continue; // the epilogue recomputes such columns exactly
        }
        if (S == 0.f && O != 0.f)
          ++st.zero_s_nonzero_o;
        const double s_err = std::fabs(double(S) - double(ga.s16));
        for (int kk = 0; kk < 32; ++kk) {
          const uint64_t group = blk_index * 8 + g;
          const uint32_t q = q4k_source_code(blk, g, kk);
          CHECK(u4_code(b.data(), group, kk) == q, "u4 code row=%lld g=%d",
                (long long)row, g);
          // Reconstruction of the prepared form: S16*(q-8) + C, in double.
          const double w = double(ga.s16) * (double(q) - 8.0) + double(ga.c);
          const double r = ref[sbk * 256 + g * 32 + kk];
          // S16 rounding (<= 15 |S - S16|) plus the fp32 roundings of the
          // reference (d1*q - m1) and of C.
          const double bound =
              15.0 * s_err +
              3.0 * std::ldexp(1.0, -24) *
                  (std::fabs(r) + std::fabs(O) + 16.0 * std::fabs(ga.s16)) +
              1e-30;
          const double ratio = std::fabs(w - r) / bound;
          if (ratio > st.max_weight_err_over_bound)
            st.max_weight_err_over_bound = ratio;
          CHECK(std::fabs(w - r) <= bound, "q4_K weight err %g > %g", w - r,
                bound);
        }
      }
    }
  }
}

// ---- Q4_K consumer: prologue/epilogue emulation vs exact projection -------
static float sum8_tree(const float *v) { // the kernels' xor-shuffle tree
  float l[8];
  for (int i = 0; i < 8; ++i)
    l[i] = v[i];
  for (int m = 1; m < 8; m <<= 1) {
    float n[8];
    for (int i = 0; i < 8; ++i)
      n[i] = l[i] + l[i ^ m];
    std::memcpy(l, n, sizeof(l));
  }
  return l[0];
}

struct ProjectionStats {
  double max_err_over_scale = 0, max_missing_affine = 0, max_missing_o = 0;
  double max_exact_path_err = 0;
};

static void test_q4k_projection(int64_t m, int64_t n, int64_t k, uint32_t seed,
                                bool force_overflow, ProjectionStats &ps) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> normal(0.f, 1.f);
  const int64_t blocks = n * (k / 256);
  std::vector<uint8_t> src(blocks * 144);
#ifdef HIPEP_HAVE_GGML_REFERENCE
  // Realistic blocks from GGML's own quantizer, then some edited headers.
  {
    std::vector<float> wsrc(k);
    for (int64_t row = 0; row < n; ++row) {
      const float bias = 0.05f * float(row % 5) - 0.1f; // asymmetric rows
      for (int64_t i = 0; i < k; ++i)
        wsrc[i] = 0.02f * normal(rng) + bias;
      quantize_row_q4_K_ref(wsrc.data(), src.data() + row * (k / 256) * 144, k);
    }
  }
#else
  for (int64_t i = 0; i < blocks; ++i)
    fill_q4k_header(src.data() + 144 * i, rng, 100 + i);
#endif
  if (force_overflow) // d = 60000, sc >= 2 overflows FP16 in row 0
    store16(src.data(), 0x7B53);
  std::vector<uint8_t> b(n * k / 2), s(n * k / 16), aff(blocks * 16);
  emulate_q4_k(src.data(), b.data(), s.data(), aff.data(), blocks);

  std::vector<float> A(m * k);
  for (auto &v : A)
    v = normal(rng);
  std::vector<float> W(k);
  // prologue: A16 and asum (per float4 ((x+y)+(z+w)), then 8-lane tree).
  std::vector<float> a16(m * k), asum(m * k / 32);
  for (int64_t i = 0; i < m * k; ++i)
    a16[i] = half_bits_to_float(float_to_half_bits_rn(A[i]));
  for (int64_t g = 0; g < m * k / 32; ++g) {
    float lane[8];
    for (int l = 0; l < 8; ++l) {
      const float *x = &A[32 * g + 4 * l];
      lane[l] = (x[0] + x[1]) + (x[2] + x[3]);
    }
    asum[g] = sum8_tree(lane);
  }
  const int64_t records = k / 256, groups = k / 32;
  for (int64_t col = 0; col < n; ++col) {
    dequant_q4_K(src.data() + col * records * 144, W.data(), k);
    // Epilogue correction, lane j over records j, j+8, ... then the tree.
    bool bad = false;
    std::vector<float> c(groups), s16(groups);
    for (int64_t r = 0; r < records; ++r) {
      const uint8_t *rec = aff.data() + (col * records + r) * 16;
      const Q4KHeader h = q4k_header(load32(rec), load32(rec + 4),
                                     load32(rec + 8), load32(rec + 12));
      for (int g = 0; g < 8; ++g) {
        const Q4KGroupAffine ga = q4k_group_affine(h, g);
        bad |= !is_finite_float(ga.s16);
        c[8 * r + g] = ga.c;
        s16[8 * r + g] = ga.s16;
      }
    }
    for (int64_t row = 0; row < m; ++row) {
      double exact = 0, scale = 0, main = 0;
      for (int64_t kk = 0; kk < k; ++kk) {
        exact += double(A[row * k + kk]) * W[kk];
        scale += std::fabs(double(A[row * k + kk]) * W[kk]);
        const uint32_t q = u4_code(b.data(), col * groups + kk / 32, kk % 32);
        main += double(a16[row * k + kk]) * s16[kk / 32] * (double(q) - 8.0);
      }
      float lane[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int64_t r = 0; r < records; ++r) {
        float p = lane[r % 8];
        for (int g = 0; g < 8; ++g)
          p = std::fma(c[8 * r + g], asum[row * groups + 8 * r + g], p);
        lane[r % 8] = p;
      }
      const float corr = sum8_tree(lane);
      // MatMulNBits' FP16 output of the main term.
      const float y16 = half_bits_to_float(float_to_half_bits_rn(float(main)));
      float out = y16 + corr;
      if (bad) { // exact column path: groups j, j+8, ... then the tree
        float part[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int64_t g = 0; g < groups; ++g) {
          const uint8_t *rec = aff.data() + (col * records + g / 8) * 16;
          uint32_t sc, mn;
          q4k_scale_min_words(uint32_t(g % 8), load32(rec + 4), load32(rec + 8),
                              load32(rec + 12), &sc, &mn);
          const float d1 = half_bits_to_float(load16(rec)) * float(sc);
          const float m1 = half_bits_to_float(load16(rec + 2)) * float(mn);
          for (int i = 0; i < 32; ++i) {
            const uint32_t q = u4_code(b.data(), col * groups + g, i);
            part[g % 8] += A[row * k + 32 * g + i] * (d1 * float(q) - m1);
          }
        }
        out = sum8_tree(part);
        const double e = std::fabs(out - exact) / (scale + 1e-30);
        if (e > ps.max_exact_path_err)
          ps.max_exact_path_err = e;
        CHECK(e < 1e-5, "exact path err %g", e);
        continue;
      }
      const double e = std::fabs(double(out) - exact) / (scale + 1e-30);
      if (e > ps.max_err_over_scale)
        ps.max_err_over_scale = e;
      // Tolerance: FP16 A (2^-11) + S16 (2^-11 * 15/|q-avg|) + Y16 (2^-11 of
      // the centred main term), with margin; relative to sum |A w|.
      CHECK(e < 4e-3, "q4_K projection rel err %g (row %lld col %lld)", e,
            (long long)row, (long long)col);
      // Projections that drop the affine term or only O.
      double no_o = 0;
      for (int64_t g = 0; g < groups; ++g)
        no_o += double(8.f * s16[g]) * asum[row * groups + g];
      const double miss_all = std::fabs(double(y16) - exact) / (scale + 1e-30);
      const double miss_o =
          std::fabs(double(y16) + no_o - exact) / (scale + 1e-30);
      if (miss_all > ps.max_missing_affine)
        ps.max_missing_affine = miss_all;
      if (miss_o > ps.max_missing_o)
        ps.max_missing_o = miss_o;
    }
  }
}

int main() {
  test_fp16();
  test_scale_min_words();
  for (size_t mis : {size_t(0), size_t(2)})
    for (int64_t n : {1, 2, 3, 7})
      for (int64_t k : {32, 64, 96, 4096})
        test_q8_0(n, k, mis, uint32_t(n * 131 + k + mis));
  test_q8_0(3, 32 * 701, 2, 99); // crosses workgroup tiles, odd counts
  test_q8_0(2, 32 * 1024, 0, 98);
  std::printf("q8_0 convert: 2 phases x shapes, all 256 codes, special d\n");

  Q4KStats st;
  for (int64_t n : {1, 2, 3, 5})
    for (int64_t k : {256, 512, 2560})
      test_q4_k(n, k, uint32_t(n * 977 + k), st);
  test_q4_k(3, 256 * 230, 7, st); // 690 superblocks: tile boundaries
  std::printf("q4_K convert: max |w'-w|/bound %.3f, non-finite S16 groups "
              "%llu, S=0 with O!=0 groups %llu\n",
              st.max_weight_err_over_bound,
              (unsigned long long)st.nonfinite_s16_groups,
              (unsigned long long)st.zero_s_nonzero_o);
  CHECK(st.zero_s_nonzero_o > 0 && st.nonfinite_s16_groups > 0,
        "edge cases not exercised");

  ProjectionStats ps;
  test_q4k_projection(1, 64, 2560, 11, false, ps);
  test_q4k_projection(5, 40, 4096, 12, false, ps);
  test_q4k_projection(9, 33, 512, 13, false, ps);
  test_q4k_projection(3, 4, 1024, 14, true, ps);
  std::printf("q4_K projection: max |out-exact|/sum|Aw| %.3e (exact path "
              "%.3e); dropping the affine term %.3e, dropping O %.3e\n",
              ps.max_err_over_scale, ps.max_exact_path_err,
              ps.max_missing_affine, ps.max_missing_o);
  CHECK(ps.max_missing_affine > 100 * ps.max_err_over_scale &&
            ps.max_missing_o > 10 * ps.max_err_over_scale,
        "missing-affine projections are not exposed");

#ifdef HIPEP_HAVE_GGML_REFERENCE
  std::printf("reference: linked GGML ggml-quants.c (bitwise vs "
              "transcription)\n");
#else
  std::printf("reference: transcription of GGML ggml-quants.c only\n");
#endif
  if (failures) {
    std::printf("PREPARED_FORMAT_REFERENCE_FAIL failures=%d checks=%llu\n",
                failures, (unsigned long long)checks);
    return 1;
  }
  std::printf("PREPARED_FORMAT_REFERENCE_PASS checks=%llu; CPU only, no "
              "device\n",
              (unsigned long long)checks);
  return 0;
}
