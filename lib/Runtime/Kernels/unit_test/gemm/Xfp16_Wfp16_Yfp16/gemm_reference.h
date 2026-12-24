/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Host-only part of the fp16 GEMM leaf: the case description, the inputs it
 * generates, the FP32 CPU reference and reference packets. test_gemm.cpp and
 * reference_producer.cpp include it, so a packet written on another host
 * holds the reference the leaf itself would compute (see README.md,
 * "Reference packets").
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

struct Case {
  int m, n, k, ta, tb, c0, c1;
  float alpha, beta;
  const char* phase;
  int batches = 1, a_group = 1, b_group = 1;
  int64_t sa = -1, sb = -1, sc = -1, sy = -1;
};

inline Case normalizedCase(Case t) {
  if (t.m <= 0 || t.n <= 0 || t.k < 0 || t.ta < 0 || t.ta > 1 ||
      t.tb < 0 || t.tb > 1 || t.batches < 1 || t.batches > 65535 ||
      t.a_group < 1 || t.b_group < 1 || t.batches % t.a_group ||
      t.batches % t.b_group || t.sa < -1 || t.sb < -1 || t.sc < -1 ||
      t.sy < -1 || !std::isfinite(t.alpha) || !std::isfinite(t.beta))
    throw std::invalid_argument("GEMM: invalid dimensions, groups, strides or scales");
  if (t.c1 == -1) t.c1 = t.n;
  if ((t.c0 != 1 && t.c0 != t.m) || (t.c1 != 1 && t.c1 != t.n))
    throw std::invalid_argument("GEMM: invalid C broadcast");
  if (t.sa < 0) t.sa = int64_t(t.m) * t.k;
  if (t.sb < 0) t.sb = int64_t(t.n) * t.k;
  if (t.sc < 0) t.sc = int64_t(t.c0) * t.c1;
  if (t.sy < 0) t.sy = int64_t(t.m) * t.n;
  if (t.batches > 1 && t.sy < int64_t(t.m) * t.n)
    throw std::invalid_argument("GEMM: overlapping output batches");
  return t;
}

inline size_t operandCount(int batches, int group, int64_t stride,
                           uint64_t matrix, size_t element) {
  const uint64_t last = uint64_t(batches / group - 1);
  const uint64_t limit = uint64_t(PTRDIFF_MAX) / element;
  if (matrix > limit || (last && uint64_t(stride) > (limit - matrix) / last))
    throw std::invalid_argument("GEMM: operand extent overflow");
  return size_t(last * uint64_t(stride) + matrix);
}

inline void cpuReference(const std::vector<float>& a, const std::vector<float>& b,
                         const std::vector<float>& c, std::vector<float>& y,
                         const Case& t) {
  // Independent FP32 accumulators across output columns make NN references
  // vectorizable without reassociating the reduction over K.
  auto rows = [&](int64_t first, int64_t last) {
    for (int64_t index = first; index < last; ++index) {
      const int batch = int(index / t.m), row = int(index % t.m);
      const size_t ao = size_t(batch / t.a_group) * t.sa;
      const size_t bo = size_t(batch / t.b_group) * t.sb;
      const size_t co = size_t(batch) * t.sc, yo = size_t(batch) * t.sy;
      for (int j = 0; j < t.n; j += 16) {
        float acc[16] = {};
        const int width = std::min(16, t.n - j);
        for (int kk = 0; kk < t.k; ++kk) {
          const float av = a[ao + (t.ta ? size_t(kk)*t.m+row : size_t(row)*t.k+kk)];
          for (int v = 0; v < width; ++v) {
            const float bv = b[bo + (t.tb ? size_t(j+v)*t.k+kk : size_t(kk)*t.n+j+v)];
            acc[v] += av * bv;
          }
        }
        for (int v = 0; v < width; ++v) {
          float value = t.alpha * acc[v];
          if (t.beta != 0.0f)
            value += t.beta * c[co + size_t(t.c0 == 1 ? 0 : row)*t.c1 + (t.c1 == 1 ? 0 : j+v)];
          y[yo + size_t(row)*t.n+j+v] = value;
        }
      }
    }
  };
  const int64_t total = int64_t(t.batches) * t.m;
  const unsigned hw = std::thread::hardware_concurrency();
  const unsigned threads = unsigned(std::min<int64_t>(hw ? hw : 4, total));
  const int64_t chunk = (total + threads - 1) / threads;
  std::vector<std::thread> pool;
  for (unsigned i = 0; i < threads; ++i) {
    const int64_t first = i * chunk, last = std::min(total, first + chunk);
    if (first < last) pool.emplace_back(rows, first, last);
  }
  for (auto& thread : pool) thread.join();
}

// The case's shape key, as printed in UT_TIMING / CSV rows.
inline std::string caseShape(const Case& t) {
  std::ostringstream description;
  description << "M" << t.m << "_N" << t.n << "_K" << t.k << "_ta" << t.ta << "_tb" << t.tb;
  if (t.beta != 0) {
    description << "_bias";
    if (t.c0 != 1 || t.c1 != t.n) description << "_crows" << t.c0 << "_ccols" << t.c1;
    if (t.beta != 1) description << "_beta" << std::setprecision(9) << t.beta;
  }
  if (t.alpha != 1) description << "_alpha" << std::setprecision(9) << t.alpha;
  if (t.batches != 1 || t.a_group != 1 || t.b_group != 1)
    description << "_B" << t.batches << "_ag" << t.a_group << "_bg" << t.b_group;
  if (t.sa != int64_t(t.m)*t.k || t.sb != int64_t(t.n)*t.k ||
      t.sc != int64_t(t.c0)*t.c1 || t.sy != int64_t(t.m)*t.n)
    description << "_sa" << t.sa << "_sb" << t.sb << "_sc" << t.sc << "_sy" << t.sy;
  return description.str();
}

inline uint32_t caseSeed(const Case& t) {
  return uint32_t(1234 + t.m + t.n + t.k + t.ta + t.tb + t.batches);
}

// Uniform [-0.5, 0.5) from one 32-bit draw, spelled out so every host makes
// the same value: the top 24 bits times 2^-24, scaled and shifted in float.
// This is what std::uniform_real_distribution<float>(-0.5f, 0.5f) computes
// with the MSVC library the leaf has always been built with on Windows, so
// the inputs are unchanged there; libstdc++'s distribution rounds
// differently.
inline float utUniform(std::mt19937& rng) {
  const float canonical = float(uint32_t(rng()) >> 8) * 0x1p-24f;
  return canonical * (0.5f - -0.5f) + -0.5f;
}

// Fills A, B and C in the leaf's fixed order. The float copies are optional
// (a reference packet makes them unnecessary).
template <class E, class O, class ToE, class EToF, class ToO, class OToF>
inline void generateInputs(const Case& t, std::vector<E>& a, std::vector<E>& b,
                           std::vector<O>& c, std::vector<float>* af,
                           std::vector<float>* bf, std::vector<float>* cf,
                           ToE toE, EToF eToF, ToO toO, OToF oToF) {
  std::mt19937 rng(caseSeed(t));
  for (size_t i = 0; i < a.size(); ++i) { a[i] = toE(utUniform(rng)); if (af) (*af)[i] = eToF(a[i]); }
  for (size_t i = 0; i < b.size(); ++i) { b[i] = toE(utUniform(rng)); if (bf) (*bf)[i] = eToF(b[i]); }
  for (size_t i = 0; i < c.size(); ++i) { c[i] = toO(utUniform(rng)); if (cf) (*cf)[i] = oToF(c[i]); }
}

// FNV-1a over 64-bit little-endian words (bytes past the last full word are
// folded one at a time); identifies the exact input bit patterns.
inline uint64_t digest64(const void* data, size_t bytes, uint64_t h = 1469598103934665603ull) {
  const unsigned char* p = static_cast<const unsigned char*>(data);
  size_t i = 0;
  for (; i + 8 <= bytes; i += 8) {
    uint64_t w;
    std::memcpy(&w, p + i, 8);
    h = (h ^ w) * 1099511628211ull;
  }
  for (; i < bytes; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}

template <class E, class O>
inline uint64_t inputDigest(const std::vector<E>& a, const std::vector<E>& b,
                            const std::vector<O>& c) {
  uint64_t h = digest64(a.data(), a.size() * sizeof(E));
  h = digest64(b.data(), b.size() * sizeof(E), h);
  return digest64(c.data(), c.size() * sizeof(O), h);
}

// A reference packet: one header line binding the leaf, every case field, the
// seed, the operand extents and the input digest, then the FP32 reference as
// raw little-endian floats with their own digest in the header.
inline std::string packetHeader(const char* leaf, const Case& t, size_t ac, size_t bc,
                                size_t cc, size_t yc, uint64_t inputs) {
  uint32_t alpha, beta;
  std::memcpy(&alpha, &t.alpha, 4);
  std::memcpy(&beta, &t.beta, 4);
  std::ostringstream s;
  s << "HIPDNN_GEMM_REFERENCE v1 leaf=" << leaf << " shape=" << caseShape(t)
    << " m=" << t.m << " n=" << t.n << " k=" << t.k << " ta=" << t.ta << " tb=" << t.tb
    << " c0=" << t.c0 << " c1=" << t.c1 << " alpha=" << std::hex << alpha << " beta=" << beta
    << std::dec << " batches=" << t.batches << " ag=" << t.a_group << " bg=" << t.b_group
    << " sa=" << t.sa << " sb=" << t.sb << " sc=" << t.sc << " sy=" << t.sy
    << " seed=" << caseSeed(t) << " ac=" << ac << " bc=" << bc << " cc=" << cc << " yc=" << yc
    << " inputs=" << std::hex << std::setw(16) << std::setfill('0') << inputs;
  return s.str();
}

inline std::string packetPath(const std::string& dir, const char* leaf, const Case& t) {
  return dir + "/" + leaf + "__" + caseShape(t) + ".ref";
}

inline void writePacket(const std::string& path, const std::string& header,
                        const std::vector<float>& reference) {
  std::ostringstream digest;
  digest << std::hex << std::setw(16) << std::setfill('0')
         << digest64(reference.data(), reference.size() * sizeof(float));
  const std::string line = header + " reference=" + digest.str() + "\n";
  const std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) throw std::runtime_error("reference packet: cannot write " + tmp);
  const bool ok = std::fwrite(line.data(), 1, line.size(), f) == line.size() &&
                  std::fwrite(reference.data(), sizeof(float), reference.size(), f) == reference.size();
  if (std::fclose(f) != 0 || !ok) throw std::runtime_error("reference packet: write failed " + tmp);
  std::remove(path.c_str());
  if (std::rename(tmp.c_str(), path.c_str()) != 0)
    throw std::runtime_error("reference packet: rename failed " + path);
}

// Loads a packet and checks it against the expected header. Any mismatch is
// an error: the caller never falls back to computing the reference itself.
inline void readPacket(const std::string& path, const std::string& header,
                       std::vector<float>& reference, std::string& referenceDigest) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("reference packet missing: " + path);
  std::string line;
  for (int ch; (ch = std::fgetc(f)) != EOF && ch != '\n';) line.push_back(char(ch));
  const std::string prefix = header + " reference=";
  const bool headerOk = line.size() == prefix.size() + 16 && line.compare(0, prefix.size(), prefix) == 0;
  const size_t got = headerOk ? std::fread(reference.data(), sizeof(float), reference.size(), f) : 0;
  const bool atEnd = headerOk && std::fgetc(f) == EOF;
  std::fclose(f);
  if (!headerOk) throw std::runtime_error("reference packet header mismatch: " + path);
  if (got != reference.size() || !atEnd) throw std::runtime_error("reference packet size mismatch: " + path);
  std::ostringstream digest;
  digest << std::hex << std::setw(16) << std::setfill('0')
         << digest64(reference.data(), reference.size() * sizeof(float));
  referenceDigest = digest.str();
  if (line.compare(prefix.size(), 16, referenceDigest) != 0)
    throw std::runtime_error("reference packet digest mismatch: " + path);
}
