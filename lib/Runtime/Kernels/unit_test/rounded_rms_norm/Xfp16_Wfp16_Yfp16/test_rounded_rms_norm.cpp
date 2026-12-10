/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

#include "../../common/hip_adaptive_timing.h"
#include "../../common/ut_case_input.h"
#include "hip_custom_kernels.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace timing = hipdnn_ep_test::timing;
namespace arg = hipdnn_ep_test::input;
constexpr char kLeaf[] = "rounded_rms_norm/Xfp16_Wfp16_Yfp16";
constexpr char kEntry[] = "hip_rounded_rms_norm";
constexpr float kEps = 1e-6f;
constexpr size_t kRotationBytes = size_t(128) << 20;

struct Buffer {
  _Float16 *p = nullptr;
  explicit Buffer(size_t n) {
    timing::checkHip(hipMalloc(&p, n * sizeof(*p)), "allocate");
  }
  ~Buffer() { (void)hipFree(p); }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
};

struct Copies {
  int n;
  size_t size;
  int count() const { return n; }
  size_t bytes() const { return size; }
};

__global__ void holdStream(const volatile int *release) {
  for (int i = 0; i < (1 << 16) && !*release; ++i)
    __builtin_amdgcn_s_sleep(127);
}

void record(const std::string &shape, bool pass, double ms) {
  const char *config = "fixed:32lanes_per_row";
  const char *verdict = pass ? "PASS" : "FAIL";
  timing::emitCsvBinding(shape, config, verdict, pass ? 0.0 : 1.0, ms);
  if (const char *path = std::getenv("HIPDNN_RESULTS_CSV")) {
    const bool header =
        std::ifstream(path).peek() == std::ifstream::traits_type::eof();
    std::ofstream out(path, std::ios::app);
    if (header)
      out << "op,leaf,arch,mode,shape,config,time_ms,relL2,verdict\n";
    out << "rounded_rms_norm,Xfp16_Wfp16_Yfp16,"
        << timing::envOr("HIPDNN_RESULTS_ARCH", "unknown") << ','
        << timing::envOr("HIPDNN_RESULTS_MODE", "lookup") << ',' << shape << ','
        << config << ',' << ms << ',' << (pass ? 0 : 1) << ',' << verdict
        << '\n';
    if (!out)
      throw std::runtime_error("cannot write results.csv");
  }
}

bool run(int rows, int skew, hipStream_t stream, int *release) {
  const std::string shape =
      "rows" + std::to_string(rows) + "_offset" + std::to_string(skew);
  timing::CaseScope scope(kLeaf, shape, kEntry);
  const size_t n = size_t(rows) * 64;
  const size_t guard = 16 + skew; // offset in half elements
  const size_t stride = ((n + 64 + 2 * guard + 127) / 128) * 128;
  std::vector<_Float16> inputs(stride), expected(n + 2 * guard, _Float16(111));
  auto *x = inputs.data() + guard;
  auto *gain = x + n;
  constexpr _Float16 alpha = _Float16(0.353515625f);
  gain[64] = alpha;
  auto scaled = expected;
  constexpr float gains[] = {0, -0.0f, 0.75f, -1.375f, 1.3f, -1.7f};
  for (int c = 0; c < 64; ++c)
    gain[c] = _Float16(gains[c % 6]);
  // Each row has small integer mantissas and a common power of two. Its
  // sum of squares is exactly representable in FP32, independently of the
  // reduction tree. Use an ordinary host sum, not a shuffle emulation.
  constexpr float factors[] = {1, 0, 4096, 0x1p-24f};
  bool witness = false, mergedWitness = false;
  for (int r = 0; r < rows; ++r) {
    const size_t start = size_t(r) * 64;
    double sum = 0;
    for (int c = 0; c < 64; ++c) {
      x[start + c] =
          _Float16(((5 * c + 3 * (r % 17)) % 17 - 8) * factors[r % 4]);
      const double v = x[start + c];
      sum += v * v;
    }
    const float rms = std::sqrt(float(sum / 64) + kEps);
    for (int c = 0; c < 64; ++c) {
      const float normalized = float(x[start + c]) / rms;
      const auto early = _Float16(float(_Float16(normalized)) * float(gain[c]));
      witness |= early != _Float16(normalized * float(gain[c]));
      expected[guard + start + c] = early;
      const auto post = _Float16(float(early) * float(alpha));
      scaled[guard + start + c] = post;
      mergedWitness |=
          post != _Float16(float(_Float16(normalized)) *
                           float(_Float16(float(gain[c]) * float(alpha))));
    }
  }
  if (!witness || !mergedWitness)
    throw std::runtime_error("test data lost a rounding witness");

  const bool warm =
      rows < 256 || std::string(timing::envOr("HIPDNN_KERNEL_UT_WARM")) == "1";
  const size_t bytes = sizeof(_Float16) * stride;
  Copies copies{
      warm ? 1 : int(std::max<size_t>(1, (kRotationBytes + bytes - 1) / bytes)),
      bytes};
  Buffer input(copies.n * stride), output(expected.size());
  timing::checkHip(
      hipMemcpy(input.p, inputs.data(), bytes, hipMemcpyHostToDevice),
      "upload");
  for (int done = 1; done < copies.n; done *= 2)
    timing::checkHip(hipMemcpy(input.p + done * stride, input.p,
                               std::min(done, copies.n - done) * bytes,
                               hipMemcpyDeviceToDevice),
                     "rotate inputs");
  auto launch = [&](int copy) {
    auto *v = input.p + copy * stride + guard;
    return hip_rounded_rms_norm(stream, v, v + n, output.p + guard, rows, kEps);
  };
  std::vector<_Float16> actual(expected.size(), _Float16(111));
  const size_t resultBytes = actual.size() * sizeof(_Float16);
  timing::checkHip(
      hipMemcpy(output.p, actual.data(), resultBytes, hipMemcpyHostToDevice),
      "initialize output and guards");
  timing::checkHip(static_cast<hipError_t>(launch(0)), "launch");
  timing::checkHip(hipStreamSynchronize(stream), "synchronize");
  timing::checkHip(
      hipMemcpy(actual.data(), output.p, resultBytes, hipMemcpyDeviceToHost),
      "download");
  bool pass =
      std::memcmp(actual.data(), expected.data(), resultBytes) == 0;
  auto *v = input.p + guard;
  pass &= hip_rounded_rms_norm_scaled(stream, v, v + n, output.p + guard,
                                      rows, kEps, nullptr) < 0;
  timing::checkHip(static_cast<hipError_t>(hip_rounded_rms_norm_scaled(
                       stream, v, v + n, output.p + guard, rows, kEps,
                       v + n + 64)),
                   "launch scaled");
  timing::checkHip(hipStreamSynchronize(stream), "synchronize scaled");
  timing::checkHip(hipMemcpy(actual.data(), output.p, resultBytes,
                             hipMemcpyDeviceToHost), "download scaled");
  pass &= std::memcmp(actual.data(), scaled.data(), resultBytes) == 0;
  double ms = 0.0;
  if (pass)
    ms = timing::adaptiveRotatedMeanMs(
        stream, copies, launch, release,
        [&](const int *flag) { holdStream<<<1, 1, 0, stream>>>(flag); }, warm,
        kRotationBytes, "rounded_rms_norm", kEntry);
  record(shape, pass, ms);
  std::printf("%s %s\n", pass ? "PASS" : "FAIL", shape.c_str());
  return pass;
}

// Two unequal segments cross an eight-row block boundary. Check both source
// layouts, different gains and a guarded, odd-half-offset BHSD destination.
bool checkJoint(hipStream_t stream, bool tokenMajor) {
  constexpr int B = 2, H = 3, S0 = 5, S1 = 6, S = S0 + S1;
  constexpr int n0 = B * H * S0 * 64, n1 = B * H * S1 * 64;
  std::vector<_Float16> inputs(n0 + n1 + 129), expect(n0 + n1 + 2, 73);
  auto x0 = inputs.data(), x1 = x0 + n0, g0 = x1 + n1, g1 = g0 + 64;
  const _Float16 alpha = g1[64] = _Float16(-0.67f);
  for (int c = 0; c < 64; ++c) {
    g0[c] = _Float16(1.05f - float(c % 5));
    g1[c] = _Float16(-0.95f + float(c % 3));
  }
  for (int b = 0; b < B; ++b)
    for (int h = 0; h < H; ++h)
      for (int t = 0; t < S; ++t) {
        const auto len = t < S0 ? S0 : S1, local = t < S0 ? t : t - S0;
        const auto src =
            tokenMajor ? (b * len + local) * H + h : (b * H + h) * len + local;
        auto x = (t < S0 ? x0 : x1) + src * 64;
        auto g = t < S0 ? g0 : g1;
        constexpr float factors[] = {1, 0, 0x1p-24f, 4096};
        float squares = 0;
        for (int c = 0; c < 64; ++c) {
          x[c] = _Float16(((c * 5 + t * 7 + h + b) % 17 - 8) *
                          factors[(b + h + t) % 4]);
          if (b == 0 && h == 0 && c == 31 && (t == S0 - 1 || t == S0))
            x[c] = t == S0 ? std::numeric_limits<float>::quiet_NaN()
                           : -std::numeric_limits<float>::infinity();
          squares += float(x[c]) * float(x[c]);
        }
        float rms = std::sqrt(squares / 64 + kEps);
        for (int c = 0; c < 64; ++c) {
          auto normalized = _Float16(float(x[c]) / rms);
          auto gained = _Float16(float(normalized) * float(g[c]));
          expect[1 + ((b * H + h) * S + t) * 64 + c] =
              _Float16(float(gained) * float(alpha));
        }
      }
  Buffer in(inputs.size()), out(expect.size());
  std::vector<_Float16> actual(expect.size(), 73);
  auto bytes = actual.size() * sizeof(_Float16);
  timing::checkHip(hipMemcpy(in.p, inputs.data(),
                             inputs.size() * sizeof(_Float16),
                             hipMemcpyHostToDevice),
                   "upload joint");
  timing::checkHip(
      hipMemcpy(out.p, actual.data(), bytes, hipMemcpyHostToDevice),
      "guard joint");
  auto launch = [&](int first, int mode) {
    return hip_joint_rounded_rms(stream, in.p, in.p + n0 + n1, in.p + n0,
                                 in.p + n0 + n1 + 64, in.p + n0 + n1 + 128,
                                 out.p + 1, B, H, first, S1, mode, kEps);
  };
  if (launch(INT32_MAX, tokenMajor) >= 0 || launch(0, tokenMajor) >= 0 ||
      launch(S0, 2) >= 0)
    return false;
  timing::checkHip(static_cast<hipError_t>(launch(S0, tokenMajor)),
                   "launch joint");
  timing::checkHip(hipStreamSynchronize(stream), "synchronize joint");
  timing::checkHip(
      hipMemcpy(actual.data(), out.p, bytes, hipMemcpyDeviceToHost),
      "download joint");
  for (size_t i = 0; i < actual.size(); ++i)
    if (std::isnan(float(expect[i]))
            ? !std::isnan(float(actual[i]))
            : std::memcmp(&expect[i], &actual[i], sizeof(_Float16)) != 0)
      return false;
  return true;
}
} // namespace

int main(int argc, char **argv) {
  try {
    int coverage = int(arg::integer(timing::envOr("HIPDNN_UT_COVERAGE", "3"),
                                    "coverage", 1, 3));
    int rows = 0, skew = -1;
    bool suite = false;
    for (int i = 1; i < argc; ++i) {
      const std::string key = argv[i];
      const std::string value = arg::value(argc, argv, i);
      if (key == "--rows" && !rows)
        rows = int(arg::integer(value, "rows"));
      else if (key == "--offset" && skew < 0)
        skew = int(arg::integer(value, "offset", 0, 1));
      else if (key == "--coverage" && !suite) {
        coverage = int(arg::integer(value, "coverage", 1, 3));
        suite = true;
      } else
        throw std::invalid_argument("unknown or repeated option: " + key);
    }
    if ((!rows && skew >= 0) || (rows && suite))
      throw std::invalid_argument("use --coverage or --rows [--offset]");
    hipStream_t stream;
    int *release = nullptr;
    timing::checkHip(hipStreamCreate(&stream), "create stream");
    timing::checkHip(hipHostMalloc(&release, sizeof(int),
                                   hipHostMallocMapped | hipHostMallocCoherent),
                     "allocate gate");
    bool ok =
        hip_rounded_rms_norm(stream, nullptr, nullptr, nullptr, 0, kEps) == 0;
    ok &= hip_rounded_rms_norm_scaled(stream, nullptr, nullptr, nullptr, 0,
                                      kEps, nullptr) == 0;
    if (rows)
      ok = run(rows, std::max(0, skew), stream, release) && ok;
    else {
      for (bool tokenMajor : {false, true})
        ok = checkJoint(stream, tokenMajor) && ok;
      constexpr int shapes[] = {1, 9, 1024, 8, 257, 7680, 7, 8193, 49152};
      std::printf("coverage=%d: %d row counts x 2 alignments\n", coverage,
                  3 * coverage);
      for (int i = 0; i < 3 * coverage; ++i)
        for (int offset : {0, 1})
          ok = run(shapes[i], offset, stream, release) && ok;
    }
    timing::checkHip(hipFreeHost(release), "free gate");
    timing::checkHip(hipStreamDestroy(stream), "destroy stream");
    return ok ? 0 : 1;
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 2;
  }
}
