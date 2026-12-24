/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
// Offline sweep for wrap_gemm's hipBLASLt LUT (../README.md).
//
// For each problem of an inventory csv (scripts/gemm_lut.py), builds the
// hipBLASLt problem the way wrap_gemm does (real/gemm.cpp) and times a
// candidate set that holds everything wrap_gemm's own selection times -- the
// first 16 supported algos of getAllAlgos, or its heuristic fallback -- plus
// hipBLASLt's heuristic picks and further enumerated algos. The fastest one is
// written out together with the best of wrap_gemm's own candidates, measured
// in the same rounds, so a table built from the output is no slower than the
// runtime selection it replaces.
//
//   gemm-lut-sweep --shapes ../shapes/sd_family.csv --out results.csv
//
// Host code only; lib/Runtime/CMakeLists.txt builds it (target gemm-lut-sweep)
// against the runtime's SDK and installs it to bin/.

#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define HIP_OK(x)                                                              \
  do {                                                                         \
    hipError_t e_ = (x);                                                       \
    if (e_ != hipSuccess) {                                                    \
      fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x,                \
              hipGetErrorString(e_));                                          \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)
#define BLAS_OK(x)                                                             \
  do {                                                                         \
    hipblasStatus_t s_ = (x);                                                  \
    if (s_ != HIPBLAS_STATUS_SUCCESS) {                                        \
      fprintf(stderr, "%s:%d %s: status %d\n", __FILE__, __LINE__, #x,         \
              (int)s_);                                                        \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

namespace {

struct Options {
  std::string shapes, out;
  std::vector<int> only;
  int max_candidates = 0;            // 0: every supported algo
  int heuristic = 32;                // heuristic picks requested
  size_t max_workspace = 1ULL << 30; // candidates needing more are skipped
  int confirm = 8;                   // screen leaders timed again in rounds
  int confirm_main = 3; // wrap_gemm's own leaders always among them
  int rounds = 7;
  double screen_ms = 10; // GPU time per candidate when screening
  double round_ms = 25;  // GPU time per candidate per round
  unsigned seed = 1;
  bool verbose = false; // every timed candidate to stderr
};

struct Problem {
  int64_t m, n, k;
  int trans_a, trans_b, bias;
  std::string type, models;
  // When given, the solutions timed in the rounds instead of the screen
  // leaders, together with wrap_gemm's own leaders: the leaders of earlier
  // sweeps, timed against each other.
  std::vector<int> finalists;
};

struct TypeInfo {
  hipDataType data;
  hipblasComputeType_t compute;
  hipDataType scale;
  size_t elem;
  double tol; // largest |candidate - reference| over max |reference|
};

bool typeInfo(const std::string &t, TypeInfo &ti) {
  if (t == "f16")
    ti = {HIP_R_16F, HIPBLAS_COMPUTE_32F, HIP_R_32F, 2, 1e-2};
  else if (t == "f32")
    ti = {HIP_R_32F, HIPBLAS_COMPUTE_32F, HIP_R_32F, 4, 1e-4};
  else if (t == "f64")
    ti = {HIP_R_64F, HIPBLAS_COMPUTE_64F, HIP_R_64F, 8, 1e-9};
  else if (t == "bf16")
    ti = {HIP_R_16BF, HIPBLAS_COMPUTE_32F, HIP_R_32F, 2, 5e-2};
  else
    return false;
  return true;
}

uint16_t toHalf(float f) {
  uint32_t x;
  memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000;
  const int32_t exp = int32_t((x >> 23) & 0xff) - 127 + 15;
  uint32_t mant = x & 0x7fffff;
  if (((x >> 23) & 0xff) == 0xff)
    return uint16_t(sign | 0x7c00 | (mant ? 0x200 : 0));
  if (exp >= 31)
    return uint16_t(sign | 0x7c00);
  if (exp <= 0) {
    if (exp < -10)
      return uint16_t(sign);
    mant |= 0x800000;
    const int shift = 14 - exp;
    uint32_t h = mant >> shift;
    const uint32_t rem = mant & ((1u << shift) - 1), half = 1u << (shift - 1);
    if (rem > half || (rem == half && (h & 1)))
      ++h;
    return uint16_t(sign | h);
  }
  uint32_t h = sign | (uint32_t(exp) << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1fff;
  if (rem > 0x1000 || (rem == 0x1000 && (h & 1)))
    ++h;
  return uint16_t(h);
}

float fromHalf(uint16_t h) {
  uint32_t sign = uint32_t(h & 0x8000) << 16, exp = (h >> 10) & 0x1f,
           mant = h & 0x3ff, x;
  if (exp == 0) {
    if (mant == 0) {
      x = sign;
    } else {
      exp = 127 - 15 + 1;
      while (!(mant & 0x400)) {
        mant <<= 1;
        --exp;
      }
      x = sign | (exp << 23) | ((mant & 0x3ff) << 13);
    }
  } else if (exp == 31) {
    x = sign | 0x7f800000 | (mant << 13);
  } else {
    x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float f;
  memcpy(&f, &x, 4);
  return f;
}

uint16_t toBf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  u += 0x7fff + ((u >> 16) & 1);
  return uint16_t(u >> 16);
}

float fromBf16(uint16_t b) {
  const uint32_t u = uint32_t(b) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// Device buffer of `count` uniform(-1, 1) values of type `t`.
void *randomBuffer(const std::string &t, size_t count, std::mt19937 &rng) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  TypeInfo ti{};
  typeInfo(t, ti);
  std::vector<unsigned char> host(count * ti.elem);
  for (size_t i = 0; i < count; ++i) {
    const float v = dist(rng);
    if (t == "f16") {
      const uint16_t h = toHalf(v);
      memcpy(&host[i * 2], &h, 2);
    } else if (t == "bf16") {
      const uint16_t h = toBf16(v);
      memcpy(&host[i * 2], &h, 2);
    } else if (t == "f32") {
      memcpy(&host[i * 4], &v, 4);
    } else {
      const double d = v;
      memcpy(&host[i * 8], &d, 8);
    }
  }
  void *dev = nullptr;
  HIP_OK(hipMalloc(&dev, host.size()));
  HIP_OK(hipMemcpy(dev, host.data(), host.size(), hipMemcpyHostToDevice));
  return dev;
}

std::vector<double> readBack(const std::string &t, const void *dev,
                             size_t count) {
  TypeInfo ti{};
  typeInfo(t, ti);
  std::vector<unsigned char> host(count * ti.elem);
  HIP_OK(hipMemcpy(host.data(), dev, host.size(), hipMemcpyDeviceToHost));
  std::vector<double> out(count);
  for (size_t i = 0; i < count; ++i) {
    if (t == "f16" || t == "bf16") {
      uint16_t h;
      memcpy(&h, &host[i * 2], 2);
      out[i] = t == "f16" ? fromHalf(h) : fromBf16(h);
    } else if (t == "f32") {
      float f;
      memcpy(&f, &host[i * 4], 4);
      out[i] = f;
    } else {
      memcpy(&out[i], &host[i * 8], 8);
    }
  }
  return out;
}

// The hipBLASLt problem of wrap_gemm (real/gemm.cpp): row-major Y = A*B (+
// bias) run as column-major Y^T = B^T * A^T, so hipBLASLt's A is the B buffer.
struct Gemm {
  hipblasLtMatmulDesc_t desc = nullptr;
  hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  Gemm(const Problem &p, const TypeInfo &ti, const void *bias) {
    const int64_t a_rows = p.trans_b ? p.k : p.n,
                  a_cols = p.trans_b ? p.n : p.k;
    const int64_t b_rows = p.trans_a ? p.m : p.k,
                  b_cols = p.trans_a ? p.k : p.m;
    BLAS_OK(hipblasLtMatrixLayoutCreate(&a, ti.data, a_rows, a_cols, a_rows));
    BLAS_OK(hipblasLtMatrixLayoutCreate(&b, ti.data, b_rows, b_cols, b_rows));
    BLAS_OK(hipblasLtMatrixLayoutCreate(&c, ti.data, p.n, p.m, p.n));
    BLAS_OK(hipblasLtMatmulDescCreate(&desc, ti.compute, ti.scale));
    const hipblasOperation_t op_a = p.trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    const hipblasOperation_t op_b = p.trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    BLAS_OK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA,
                                            &op_a, sizeof(op_a)));
    BLAS_OK(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB,
                                            &op_b, sizeof(op_b)));
    if (p.bias) {
      const hipblasLtEpilogue_t epi = HIPBLASLT_EPILOGUE_BIAS;
      const hipDataType bias_type = ti.data;
      BLAS_OK(hipblasLtMatmulDescSetAttribute(
          desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
      BLAS_OK(hipblasLtMatmulDescSetAttribute(
          desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
      BLAS_OK(hipblasLtMatmulDescSetAttribute(
          desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type,
          sizeof(bias_type)));
    }
  }
  ~Gemm() {
    hipblasLtMatrixLayoutDestroy(a);
    hipblasLtMatrixLayoutDestroy(b);
    hipblasLtMatrixLayoutDestroy(c);
    hipblasLtMatmulDescDestroy(desc);
  }
};

std::vector<hipblasLtMatmulHeuristicResult_t>
heuristic(hipblasLtHandle_t handle, const Gemm &g, size_t ws, int count) {
  hipblasLtMatmulPreference_t pref = nullptr;
  if (hipblasLtMatmulPreferenceCreate(&pref) != HIPBLAS_STATUS_SUCCESS)
    return {};
  hipblasLtMatmulPreferenceSetAttribute(
      pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
  std::vector<hipblasLtMatmulHeuristicResult_t> out(count);
  int got = 0;
  if (hipblasLtMatmulAlgoGetHeuristic(handle, g.desc, g.a, g.b, g.c, g.c, pref,
                                      count, out.data(),
                                      &got) != HIPBLAS_STATUS_SUCCESS)
    got = 0;
  hipblasLtMatmulPreferenceDestroy(pref);
  out.resize(got);
  return out;
}

struct Candidate {
  hipblasLtMatmulHeuristicResult_t h;
  int solution;
  bool in_main = false, in_heuristic = false;
  int heuristic_rank = -1;
  double screen_us = INFINITY;
  std::vector<double> rounds;
  double median_us = INFINITY;
};

struct Runner {
  hipblasLtHandle_t handle;
  hipStream_t stream;
  const Gemm &g;
  const void *a, *b; // the wrap_gemm A and B buffers
  void *d;
  void *ws;
  bool f64;
  hipEvent_t start, stop;

  hipblasStatus_t run(Candidate &c, void *out) {
    const float alpha = 1.0f, beta = 0.0f;
    const double alpha_d = 1.0, beta_d = 0.0;
    const void *pa = f64 ? (const void *)&alpha_d : (const void *)&alpha;
    const void *pb = f64 ? (const void *)&beta_d : (const void *)&beta;
    const size_t wss = c.h.workspaceSize;
    return hipblasLtMatmul(handle, g.desc, pa, b, g.a, a, g.b, pb, out, g.c,
                           out, g.c, &c.h.algo, wss ? ws : nullptr, wss,
                           stream);
  }

  // Mean GPU time of `iters` back-to-back runs, in microseconds; NAN on error.
  double time(Candidate &c, int iters) {
    if (hipEventRecord(start, stream) != hipSuccess)
      return NAN;
    for (int i = 0; i < iters; ++i)
      if (run(c, d) != HIPBLAS_STATUS_SUCCESS)
        return NAN;
    if (hipEventRecord(stop, stream) != hipSuccess ||
        hipEventSynchronize(stop) != hipSuccess)
      return NAN;
    float ms = 0;
    if (hipEventElapsedTime(&ms, start, stop) != hipSuccess)
      return NAN;
    return 1000.0 * ms / iters;
  }
};

int iterationsFor(double budget_ms, double us, int lo, int hi) {
  if (!(us > 0))
    return lo;
  return std::max(lo, std::min(hi, int(std::ceil(budget_ms * 1000.0 / us))));
}

double median(std::vector<double> v) {
  if (v.empty())
    return INFINITY;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

std::string csvField(std::string s) {
  if (s.find_first_of(",\"") == std::string::npos)
    return s;
  std::string q = "\"";
  for (char ch : s)
    q += ch == '"' ? std::string("\"\"") : std::string(1, ch);
  return q + "\"";
}

// Rows m,n,k,trans_a,trans_b,type,bias[,models[,finalists]], after '#'
// comments and a header; finalists are ';'-separated solution indices.
std::vector<Problem> readInventory(const std::string &path) {
  std::ifstream f(path);
  if (!f) {
    fprintf(stderr, "cannot read %s\n", path.c_str());
    exit(1);
  }
  std::vector<Problem> out;
  std::string line;
  bool header = true;
  while (std::getline(f, line)) {
    if (!line.empty() && line.back() == '\r')
      line.pop_back();
    if (line.empty() || line[0] == '#')
      continue;
    if (header) {
      header = false;
      continue;
    }
    std::vector<std::string> cols;
    std::stringstream ss(line);
    std::string col;
    while (std::getline(ss, col, ','))
      cols.push_back(col);
    if (cols.size() < 7) {
      fprintf(stderr, "bad inventory row: %s\n", line.c_str());
      exit(1);
    }
    Problem p;
    p.m = std::stoll(cols[0]);
    p.n = std::stoll(cols[1]);
    p.k = std::stoll(cols[2]);
    p.trans_a = std::stoi(cols[3]);
    p.trans_b = std::stoi(cols[4]);
    p.type = cols[5];
    p.bias = std::stoi(cols[6]);
    p.models = cols.size() > 7 ? cols[7] : "";
    if (cols.size() > 8) {
      std::stringstream fs(cols[8]);
      std::string s;
      while (std::getline(fs, s, ';'))
        if (!s.empty())
          p.finalists.push_back(std::stoi(s));
    }
    out.push_back(p);
  }
  return out;
}

// wrap_gemm's enumerateGemmAlgos with its kMaxCandidates of 16: the first
// supported algos of getAllAlgos, else the heuristic ladder.
std::vector<hipblasLtMatmulHeuristicResult_t>
mainCandidates(hipblasLtHandle_t handle, const Problem &p, const TypeInfo &ti,
               const Gemm &g,
               std::vector<hipblasLtMatmulHeuristicResult_t> &all) {
  std::vector<hipblasLtMatmulHeuristicResult_t> out;
  const hipblasOperation_t op_a = p.trans_b ? HIPBLAS_OP_T : HIPBLAS_OP_N;
  const hipblasOperation_t op_b = p.trans_a ? HIPBLAS_OP_T : HIPBLAS_OP_N;
  const float alpha = 1.0f, zero = 0.0f;
  if (hipblaslt_ext::getAllAlgos(
          handle, hipblaslt_ext::GemmType::HIPBLASLT_GEMM, op_a, op_b, ti.data,
          ti.data, ti.data, ti.data, ti.compute, all) != HIPBLAS_STATUS_SUCCESS)
    all.clear();
  for (auto &r : all) {
    if (out.size() >= 16)
      break;
    size_t need = 0;
    if (hipblaslt_ext::matmulIsAlgoSupported(handle, g.desc, &alpha, g.a, g.b,
                                             &zero, g.c, g.c, r.algo,
                                             need) != HIPBLAS_STATUS_SUCCESS)
      continue;
    out.push_back(r);
    out.back().workspaceSize = need;
  }
  if (out.empty()) {
    const std::pair<size_t, int> ladder[] = {{2ULL << 30, 16},
                                             {256ULL << 20, 16},
                                             {0, 16},
                                             {256ULL << 20, 1},
                                             {0, 1}};
    for (const auto &step : ladder) {
      out = heuristic(handle, g, step.first, step.second);
      if (!out.empty())
        break;
    }
  }
  return out;
}

struct Result {
  bool ok = false;
  Candidate win, main_best, heur_top;
  bool have_main = false, have_heur = false;
  size_t candidates = 0, main_candidates = 0;
  double max_rel_err = 0;
  std::string kernel, note;
  std::string top; // confirmed solution:us pairs, fastest first
};

Result sweep(hipblasLtHandle_t handle, hipStream_t stream, const Problem &p,
             const Options &opt, std::mt19937 &rng) {
  Result res;
  TypeInfo ti{};
  if (!typeInfo(p.type, ti)) {
    res.note = "unknown type";
    return res;
  }
  const size_t a_count = size_t(p.m) * p.k, b_count = size_t(p.k) * p.n,
               d_count = size_t(p.m) * p.n;
  void *a = randomBuffer(p.type, a_count, rng);
  void *b = randomBuffer(p.type, b_count, rng);
  void *bias = p.bias ? randomBuffer(p.type, size_t(p.n), rng) : nullptr;
  void *d = nullptr, *d_ref = nullptr, *d_cand = nullptr;
  HIP_OK(hipMalloc(&d, d_count * ti.elem));
  HIP_OK(hipMalloc(&d_ref, d_count * ti.elem));
  HIP_OK(hipMalloc(&d_cand, d_count * ti.elem));
  {
    Gemm g(p, ti, bias);

    std::vector<hipblasLtMatmulHeuristicResult_t> all;
    std::vector<Candidate> cands;
    auto find = [&](int solution) -> Candidate * {
      for (auto &c : cands)
        if (c.solution == solution)
          return &c;
      return nullptr;
    };
    auto add = [&](const hipblasLtMatmulHeuristicResult_t &h) -> Candidate * {
      hipblasLtMatmulHeuristicResult_t copy = h;
      const int solution = hipblaslt_ext::getIndexFromAlgo(copy.algo);
      if (Candidate *c = find(solution))
        return c;
      if (h.workspaceSize > opt.max_workspace)
        return nullptr;
      Candidate c;
      c.h = h;
      c.solution = solution;
      cands.push_back(c);
      return &cands.back();
    };
    for (const auto &h : mainCandidates(handle, p, ti, g, all))
      if (Candidate *c = add(h))
        c->in_main = true;
    res.main_candidates = cands.size();
    const auto heur = heuristic(handle, g, 256ULL << 20, opt.heuristic);
    for (size_t i = 0; i < heur.size(); ++i)
      if (Candidate *c = add(heur[i])) {
        c->in_heuristic = true;
        if (c->heuristic_rank < 0)
          c->heuristic_rank = int(i);
      }
    const float alpha = 1.0f, zero = 0.0f;
    for (auto &r : all) {
      if (opt.max_candidates > 0 && int(cands.size()) >= opt.max_candidates)
        break;
      hipblasLtMatmulHeuristicResult_t h = r;
      if (find(hipblaslt_ext::getIndexFromAlgo(h.algo)))
        continue;
      size_t need = 0;
      if (hipblaslt_ext::matmulIsAlgoSupported(handle, g.desc, &alpha, g.a, g.b,
                                               &zero, g.c, g.c, h.algo,
                                               need) != HIPBLAS_STATUS_SUCCESS)
        continue;
      h.workspaceSize = need;
      add(h);
    }
    res.candidates = cands.size();
    if (cands.empty()) {
      res.note = "no candidate";
    } else {
      size_t max_ws = 0;
      for (const auto &c : cands)
        max_ws = std::max(max_ws, c.h.workspaceSize);
      void *ws = nullptr;
      if (max_ws)
        HIP_OK(hipMalloc(&ws, max_ws));
      Runner r{handle, stream,          g,       a,      b, d,
               ws,     p.type == "f64", nullptr, nullptr};
      HIP_OK(hipEventCreate(&r.start));
      HIP_OK(hipEventCreate(&r.stop));

      // Screen: one warm-up (first launch loads the code object), one timed
      // run to size the batch, then a batch of about screen_ms.
      auto finalist = [&](const Candidate &c) {
        return std::find(p.finalists.begin(), p.finalists.end(), c.solution) !=
               p.finalists.end();
      };
      for (auto &c : cands) {
        if (!p.finalists.empty() && !finalist(c) && !c.in_main)
          continue;
        if (r.run(c, d) != HIPBLAS_STATUS_SUCCESS ||
            hipStreamSynchronize(stream) != hipSuccess)
          continue;
        const double est = r.time(c, 1);
        if (std::isnan(est))
          continue;
        const double us = r.time(c, iterationsFor(opt.screen_ms, est, 2, 50));
        if (!std::isnan(us))
          c.screen_us = us;
      }
      std::vector<Candidate *> order;
      for (auto &c : cands)
        if (std::isfinite(c.screen_us))
          order.push_back(&c);
      std::sort(order.begin(), order.end(),
                [](const Candidate *x, const Candidate *y) {
                  return x->screen_us < y->screen_us;
                });

      // Confirm the screen leaders, wrap_gemm's own leaders and the heuristic
      // pick in interleaved rounds (a rotating order spreads clock drift over
      // all of them) and rank by the median round.
      std::vector<Candidate *> confirm;
      auto take = [&](Candidate *c) {
        if (std::find(confirm.begin(), confirm.end(), c) == confirm.end())
          confirm.push_back(c);
      };
      int main_taken = 0;
      for (Candidate *c : order) {
        if (p.finalists.empty() ? int(confirm.size()) < opt.confirm
                                : finalist(*c))
          take(c);
        if (c->in_main && main_taken < opt.confirm_main) {
          take(c);
          ++main_taken;
        }
        if (c->heuristic_rank == 0)
          take(c);
      }
      for (int round = 0; round < opt.rounds && !confirm.empty(); ++round) {
        for (size_t i = 0; i < confirm.size(); ++i) {
          Candidate *c = confirm[(i + round) % confirm.size()];
          const double us =
              r.time(*c, iterationsFor(opt.round_ms, c->screen_us, 2, 200));
          if (!std::isnan(us))
            c->rounds.push_back(us);
        }
      }
      for (Candidate *c : confirm)
        c->median_us = median(c->rounds);
      std::sort(confirm.begin(), confirm.end(),
                [](const Candidate *x, const Candidate *y) {
                  return x->median_us < y->median_us;
                });
      if (opt.verbose) {
        for (const Candidate *c : order)
          fprintf(stderr, "    %5d %s%s screen %9.1f us%s\n", c->solution,
                  c->in_main ? "main " : "     ",
                  c->heuristic_rank >= 0 ? "heur" : "    ", c->screen_us,
                  std::find(confirm.begin(), confirm.end(), c) != confirm.end()
                      ? "  confirmed"
                      : "");
        for (const Candidate *c : confirm)
          fprintf(stderr, "    %5d median %9.1f us over %zu rounds\n",
                  c->solution, c->median_us, c->rounds.size());
      }
      for (Candidate *c : confirm) {
        if (c->in_main && !res.have_main) {
          res.main_best = *c;
          res.have_main = true;
        }
        if (c->heuristic_rank == 0) {
          res.heur_top = *c;
          res.have_heur = true;
        }
        if (std::isfinite(c->median_us)) {
          char item[48];
          snprintf(item, sizeof(item), "%s%d:%.1f", res.top.empty() ? "" : ";",
                   c->solution, c->median_us);
          res.top += item;
        }
      }

      // The fastest candidate whose output matches the reference: wrap_gemm's
      // best (or the heuristic pick when wrap_gemm would have none).
      Candidate *ref = res.have_main   ? &res.main_best
                       : res.have_heur ? &res.heur_top
                                       : nullptr;
      std::vector<double> ref_out;
      double ref_max = 0;
      if (ref && r.run(*ref, d_ref) == HIPBLAS_STATUS_SUCCESS &&
          hipStreamSynchronize(stream) == hipSuccess) {
        ref_out = readBack(p.type, d_ref, d_count);
        for (double v : ref_out)
          ref_max = std::max(ref_max, std::fabs(v));
      }
      for (Candidate *c : confirm) {
        if (!std::isfinite(c->median_us))
          continue;
        double err = 0;
        bool finite = true;
        if (!ref_out.empty()) {
          if (r.run(*c, d_cand) != HIPBLAS_STATUS_SUCCESS ||
              hipStreamSynchronize(stream) != hipSuccess)
            continue;
          const auto out = readBack(p.type, d_cand, d_count);
          for (size_t i = 0; i < d_count; ++i) {
            if (!std::isfinite(out[i])) {
              finite = false;
              break;
            }
            err = std::max(err, std::fabs(out[i] - ref_out[i]));
          }
          err /= std::max(ref_max, 1e-30);
        }
        if (!finite || err > ti.tol) {
          fprintf(stderr, "  solution %d rejected: max relative error %.3g\n",
                  c->solution, err);
          continue;
        }
        res.win = *c;
        res.max_rel_err = err;
        res.kernel = hipblaslt_ext::getKernelNameFromAlgo(handle, c->h.algo);
        res.ok = !res.kernel.empty();
        if (!res.ok)
          res.note = "no kernel name";
        break;
      }
      if (!res.ok && res.note.empty())
        res.note = "no candidate passed";
      (void)hipEventDestroy(r.start);
      (void)hipEventDestroy(r.stop);
      if (ws)
        (void)hipFree(ws);
    }
  }
  for (void *p_ : {a, b, bias, d, d_ref, d_cand})
    if (p_)
      (void)hipFree(p_);
  return res;
}

void usage() {
  fprintf(
      stderr,
      "usage: gemm-lut-sweep --shapes <inventory.csv> --out <results.csv>\n"
      "  [--only i,j,...] [--max-candidates N (0: all)] [--heuristic N]\n"
      "  [--max-workspace-mb N] [--confirm N] [--confirm-main N]\n"
      "  [--rounds N] [--screen-ms T] [--round-ms T] [--seed S] [--verbose]\n");
  exit(2);
}

} // namespace

int main(int argc, char **argv) {
  Options opt;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc)
        usage();
      return argv[++i];
    };
    if (a == "--shapes")
      opt.shapes = next();
    else if (a == "--out")
      opt.out = next();
    else if (a == "--only") {
      std::stringstream ss(next());
      std::string item;
      while (std::getline(ss, item, ','))
        opt.only.push_back(std::stoi(item));
    } else if (a == "--max-candidates")
      opt.max_candidates = std::stoi(next());
    else if (a == "--heuristic")
      opt.heuristic = std::stoi(next());
    else if (a == "--max-workspace-mb")
      opt.max_workspace = size_t(std::stoll(next())) << 20;
    else if (a == "--confirm")
      opt.confirm = std::stoi(next());
    else if (a == "--confirm-main")
      opt.confirm_main = std::stoi(next());
    else if (a == "--rounds")
      opt.rounds = std::stoi(next());
    else if (a == "--screen-ms")
      opt.screen_ms = std::stod(next());
    else if (a == "--round-ms")
      opt.round_ms = std::stod(next());
    else if (a == "--seed")
      opt.seed = unsigned(std::stoul(next()));
    else if (a == "--verbose")
      opt.verbose = true;
    else
      usage();
  }
  if (opt.shapes.empty() || opt.out.empty())
    usage();

  const std::vector<Problem> problems = readInventory(opt.shapes);
  int dev = 0;
  HIP_OK(hipGetDevice(&dev));
  hipDeviceProp_t props;
  HIP_OK(hipGetDeviceProperties(&props, dev));
  std::string arch = props.gcnArchName;
  arch = arch.substr(0, arch.find(':'));
  hipblasLtHandle_t handle;
  BLAS_OK(hipblasLtCreate(&handle));
  int version = 0;
  char revision[128] = {};
  BLAS_OK(hipblasLtGetVersion(handle, &version));
  BLAS_OK(hipblasLtGetGitRevision(handle, revision));
  hipStream_t stream;
  HIP_OK(hipStreamCreate(&stream));

  FILE *out = fopen(opt.out.c_str(), "w");
  if (!out) {
    fprintf(stderr, "cannot write %s\n", opt.out.c_str());
    return 1;
  }
  fprintf(out,
          "# gpu_arch=%s\n# hipblaslt_version=%d\n# hipblaslt_revision=%s\n",
          arch.c_str(), version, revision);
  fprintf(out, "# device=%s\n", props.name);
  // The runtime picks a table by this too (gemm_lut.h, gemmLutTableFitsGpu).
  fprintf(out, "# cu_count=%d\n", props.multiProcessorCount);
  fprintf(out,
          "m,n,k,trans_a,trans_b,type,bias,solution,kernel,workspace,us,"
          "main_solution,main_us,heuristic_solution,heuristic_us,candidates,"
          "main_candidates,source,max_rel_err,top,models\n");
  fflush(out);
  fprintf(stderr, "%s, hipBLASLt %d %s, %zu problems\n", arch.c_str(), version,
          revision, problems.size());

  std::mt19937 rng(opt.seed);
  for (size_t i = 0; i < problems.size(); ++i) {
    if (!opt.only.empty() &&
        std::find(opt.only.begin(), opt.only.end(), int(i)) == opt.only.end())
      continue;
    const Problem &p = problems[i];
    fprintf(stderr,
            "[%zu/%zu] M=%lld N=%lld K=%lld transA=%d transB=%d %s bias=%d\n",
            i + 1, problems.size(), (long long)p.m, (long long)p.n,
            (long long)p.k, p.trans_a, p.trans_b, p.type.c_str(), p.bias);
    const Result r = sweep(handle, stream, p, opt, rng);
    if (!r.ok) {
      fprintf(stderr, "  skipped: %s\n", r.note.c_str());
      continue;
    }
    const char *source = r.win.in_main        ? "main"
                         : r.win.in_heuristic ? "heuristic"
                                              : "enumerated";
    fprintf(stderr,
            "  solution %d (%s) %.1f us, wrap_gemm's best %d %.1f us (%.3fx), "
            "%zu candidates\n",
            r.win.solution, source, r.win.median_us,
            r.have_main ? r.main_best.solution : -1,
            r.have_main ? r.main_best.median_us : NAN,
            r.have_main ? r.main_best.median_us / r.win.median_us : NAN,
            r.candidates);
    fprintf(out,
            "%lld,%lld,%lld,%d,%d,%s,%d,%d,%s,%zu,%.2f,%d,%.2f,%d,%.2f,%zu,%zu,"
            "%s,%.3g,%s,%s\n",
            (long long)p.m, (long long)p.n, (long long)p.k, p.trans_a,
            p.trans_b, p.type.c_str(), p.bias, r.win.solution,
            csvField(r.kernel).c_str(), r.win.h.workspaceSize, r.win.median_us,
            r.have_main ? r.main_best.solution : -1,
            r.have_main ? r.main_best.median_us : NAN,
            r.have_heur ? r.heur_top.solution : -1,
            r.have_heur ? r.heur_top.median_us : NAN, r.candidates,
            r.main_candidates, source, r.max_rel_err, r.top.c_str(),
            csvField(p.models).c_str());
    fflush(out);
  }
  fclose(out);
  (void)hipStreamDestroy(stream);
  hipblasLtDestroy(handle);
  return 0;
}
