/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Standalone unit test for the Winograd F(2x2, 3x3) fp32 conv
 * (hip_winograd_f23_weight_transform_f32 + hip_winograd_f23_conv_f32): 3x3,
 * stride 1, pad 1, NCHW, against a CPU fp64 direct conv.
 *
 * Every shape runs every fused epilogue (bias, ReLU, LeakyRelu, and the
 * residual tail conv -> act -> * scale -> + residual -> act) with every
 * block shape (64, 32 and 80 K rows per work group), so that all six instances
 * run.
 * The input is surrounded by NaN: the kernel must read nothing outside it.
 * Further cases compare the output bits over the block shapes, and cover
 * non-finite values and the launcher's argument contract.
 *
 * Every case that passes and is large enough is timed with the shared UT timer
 * on rotated copies of its inputs. --c --h --w --k (with the optional epilogue
 * and configuration flags) run one given case through the same check and
 * timer. On a GPU without the instances every case prints SKIP.
 */

#include "hip_custom_kernels.h"

#include "../../common/hip_adaptive_timing.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

#define HIP_CHECK(call)                                                        \
  do {                                                                         \
    const hipError_t error_ = (call);                                          \
    if (error_ != hipSuccess) {                                                \
      std::cerr << "HIP failure " << hipGetErrorString(error_) << " at "       \
                << __FILE__ << ':' << __LINE__ << '\n';                        \
      std::exit(2);                                                            \
    }                                                                          \
  } while (false)

constexpr const char *kLeaf = "winograd_conv/Xfp32_Wfp32_Yfp32";

// NaN floats around the input, the store, the bias, the residual and the
// output: no kernel may use them, or write the ones around the output.
constexpr size_t kGuard = 64;
constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
constexpr float kInf = std::numeric_limits<float>::infinity();
// The value of the output before a launch.
constexpr float kUnwritten = -7.75e30f;
// A case below this many multiply-adds takes a few microseconds, too short
// for the event timer on some HIP runtimes: it is checked but not timed.
constexpr int64_t kMinTimedWork = int64_t(1) << 26;

// Tolerance per output: 2 fp32 ulps of the value plus kCondTol times the
// conditioning sum |w| * |x| of the conv (the largest one of the outputs up to
// two rows and columns away, which share its input tile), scaled as the
// epilogue scales it. The largest error measured is about 3 * 2^-24 times that
// sum.
constexpr double kCondTol = 8 * 0x1.0p-24;
constexpr double kRelL2Limit = 1e-5;

struct Shape {
  int64_t c, h, w, k;
  int min_coverage;
};

// The typical shapes. COVERAGE thins this list only.
constexpr Shape kShapes[] = {
    {8, 2, 4, 1, 1},       // the smallest shape: two tiles, one K row
    {16, 16, 16, 32, 1},   // one tile block of 64 tiles
    {32, 14, 14, 65, 1},   // K one past a block
    {48, 38, 44, 72, 1},   // partial K and tile blocks
    {24, 20, 66, 33, 2},   // C % 16 == 8, more than one block along a row
    {64, 64, 64, 64, 2},   // super-resolution trunk
    {40, 6, 512, 80, 2},   // power-of-two rows
    {128, 56, 56, 128, 3}, // ResNet stage
    {256, 28, 28, 256, 3}, // ResNet stage
    {512, 14, 14, 512, 3}, // ResNet stage
    {64, 256, 512, 64, 3}, // power-of-two rows, large image
    {64, 180, 320, 64, 3}, // super-resolution trunk, 180x320 frame
};

enum class Act { kNone, kRelu, kLeaky };

const char *act_name(Act a) {
  return a == Act::kNone ? "none" : a == Act::kRelu ? "relu" : "leaky";
}

// One epilogue: the categorical axis, run in full at every tier.
struct Epilogue {
  bool bias;
  Act act;
  float alpha; // LeakyRelu slope
  bool residual;
  float scale;
  Act post_act;
  float post_alpha;
};

constexpr Epilogue kEpilogues[] = {
    {false, Act::kNone, 0.f, false, 1.f, Act::kNone, 0.f},
    {true, Act::kNone, 0.f, false, 1.f, Act::kNone, 0.f},
    {true, Act::kRelu, 0.f, false, 1.f, Act::kNone, 0.f},
    {true, Act::kLeaky, 0.1f, false, 1.f, Act::kNone, 0.f},
    {false, Act::kRelu, 0.f, false, 1.f, Act::kNone, 0.f},
    {true, Act::kNone, 0.f, true, 1.f, Act::kNone, 0.f},
    {false, Act::kRelu, 0.f, true, 0.5f, Act::kRelu, 0.f},
    {true, Act::kLeaky, 0.2f, true, 1.f, Act::kLeaky, 0.1f},
};

class Rng {
public:
  explicit Rng(uint64_t seed) : state_(seed) {}
  uint64_t next() {
    uint64_t z = (state_ += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
  }
  // Uniform in [-1, 1).
  double uniform() {
    return static_cast<double>(next() >> 11) * 0x1.0p-52 - 1.0;
  }

private:
  uint64_t state_;
};

class DeviceBytes {
public:
  explicit DeviceBytes(size_t bytes) : bytes_(bytes) {
    if (bytes_ != 0)
      HIP_CHECK(hipMalloc(&data_, bytes_));
  }
  ~DeviceBytes() {
    if (data_)
      (void)hipFree(data_);
  }
  DeviceBytes(const DeviceBytes &) = delete;
  DeviceBytes &operator=(const DeviceBytes &) = delete;
  char *get() { return static_cast<char *>(data_); }
  size_t size() const { return bytes_; }

private:
  void *data_ = nullptr;
  size_t bytes_ = 0;
};

// Shared UT timer. The timed launches read rotated copies of the inputs, so
// that each copy has left the caches by its next read; HIPDNN_KERNEL_UT_WARM=1
// times one copy back to back instead.
constexpr size_t kColdRotationBytes = size_t(256) << 20;
// Untimed reads before the timed launches, so that the copies' initial fill
// has left the caches.
constexpr size_t kColdSettleBytes = size_t(128) << 20;
constexpr int kColdMaxCopies = 4096;

bool warm_timing() {
  const char *v = std::getenv("HIPDNN_KERNEL_UT_WARM");
  return v && v[0] == '1';
}

// Copies of the buffers one launch reads. Copy 0 is the buffers themselves;
// the others share one allocation.
class ColdCopies {
public:
  struct Part {
    const void *src;
    size_t bytes;
  };

  explicit ColdCopies(std::initializer_list<Part> parts) : parts_(parts) {
    size_t stride = 0;
    for (const Part &p : parts_) {
      offsets_.push_back(stride);
      stride += (p.bytes + 255) & ~size_t(255);
      bytes_ += p.bytes;
    }
    if (warm_timing() || bytes_ == 0)
      return;
    count_ = 1 + static_cast<int>(std::min<size_t>(
                     kColdMaxCopies - 1,
                     (kColdRotationBytes + bytes_ - 1) / bytes_));
    stride_ = stride;
    if (hipMalloc(&slab_, stride_ * (count_ - 1)) != hipSuccess) {
      std::fprintf(stderr,
                   "cold-cache copies do not fit; timing on warm caches\n");
      slab_ = nullptr;
      count_ = 1;
      return;
    }
    for (size_t i = 0; i < parts_.size(); ++i)
      if (parts_[i].bytes)
        HIP_CHECK(hipMemcpy(part(1, i), parts_[i].src, parts_[i].bytes,
                            hipMemcpyDeviceToDevice));
    for (int filled = 1; filled < count_ - 1;) {
      const int more = std::min(filled, count_ - 1 - filled);
      HIP_CHECK(hipMemcpy(static_cast<char *>(slab_) + stride_ * filled, slab_,
                          stride_ * more, hipMemcpyDeviceToDevice));
      filled += more;
    }
  }
  ~ColdCopies() {
    if (slab_)
      (void)hipFree(slab_);
  }
  ColdCopies(const ColdCopies &) = delete;
  ColdCopies &operator=(const ColdCopies &) = delete;

  int count() const { return count_; }
  size_t bytes() const { return bytes_; }
  // Part `i` of copy `c`.
  char *part(int c, size_t i) const {
    if (c == 0 || parts_[i].bytes == 0)
      return static_cast<char *>(const_cast<void *>(parts_[i].src));
    return static_cast<char *>(slab_) + stride_ * (c - 1) + offsets_[i];
  }

private:
  std::vector<Part> parts_;
  std::vector<size_t> offsets_;
  size_t bytes_ = 0;
  size_t stride_ = 0;
  int count_ = 1;
  void *slab_ = nullptr;
};

// Holds the stream until the host sets *release, so that every timed launch is
// queued before the first one runs and the reading is the GPU's time rather
// than the host's submission rate. Gives up after about 0.25 s in case the
// queue cannot take all the launches.
__global__ void hold_stream_kernel(const volatile int *release) {
  for (int spin = 0; spin < (1 << 16) && *release == 0; ++spin)
    __builtin_amdgcn_s_sleep(127);
}

// Host-mapped release flag for hold_stream_kernel, or null if unavailable.
// Coherent, so the spinning kernel sees the host's write without a flush.
int *hold_release_flag() {
  static int *flag = [] {
    void *p = nullptr;
    return hipHostMalloc(&p, sizeof(int),
                         hipHostMallocMapped | hipHostMallocCoherent) ==
                   hipSuccess
               ? static_cast<int *>(p)
               : nullptr;
  }();
  return flag;
}

// Mean milliseconds of the complete op; launch(c) reads operand copy c.
template <class Launch>
double rotated_mean_ms(hipStream_t stream, const ColdCopies &copies,
                       Launch &&launch) {
  return hipdnn_ep_test::timing::adaptiveRotatedMeanMs(
      stream, copies, launch, hold_release_flag(),
      [&](const int *flag) { hold_stream_kernel<<<1, 1, 0, stream>>>(flag); },
      warm_timing(), kColdSettleBytes, "winograd_conv",
      "hip_winograd_f23_conv_f32");
}

struct CsvRow {
  std::string shape, config;
  double time_ms = 0.0;
  double rel_l2 = 0.0;
  std::string verdict;
};

class CsvWriter {
public:
  CsvWriter() {
    const char *path = std::getenv("HIPDNN_RESULTS_CSV");
    if (!path || !path[0])
      return;
    bool need_header = true;
    if (FILE *probe = std::fopen(path, "rb")) {
      std::fseek(probe, 0, SEEK_END);
      need_header = std::ftell(probe) == 0;
      std::fclose(probe);
    }
    f_ = std::fopen(path, "a");
    if (f_ && need_header) {
      std::fprintf(f_,
                   "op,leaf,arch,mode,shape,config,time_ms,relL2,verdict\n");
      std::fflush(f_);
    }
  }
  ~CsvWriter() {
    if (f_)
      std::fclose(f_);
  }
  void write(const CsvRow &r) {
    hipdnn_ep_test::timing::emitCsvBinding(r.shape, r.config, r.verdict,
                                           r.rel_l2, r.time_ms);
    if (!f_)
      return;
    std::fprintf(f_, "%s,%s,%s,%s,%s,%s,%.6f,%.6e,%s\n",
                 env_or("HIPDNN_RESULTS_OP", "winograd_conv"),
                 env_or("HIPDNN_RESULTS_LEAF", "unknown"),
                 env_or("HIPDNN_RESULTS_ARCH", "unknown"),
                 env_or("HIPDNN_RESULTS_MODE", "unknown"), r.shape.c_str(),
                 r.config.c_str(), r.time_ms, r.rel_l2, r.verdict.c_str());
    std::fflush(f_);
  }

private:
  static const char *env_or(const char *name, const char *dflt) {
    const char *v = std::getenv(name);
    return (v && v[0]) ? v : dflt;
  }
  FILE *f_ = nullptr;
};

// One case's results.csv row, written when it goes out of scope so that a
// case returning early still reports FAIL.
struct ResultRow {
  CsvRow row;
  ResultRow(std::string shape, std::string config) {
    row.shape = std::move(shape);
    row.config = std::move(config);
    row.rel_l2 = std::numeric_limits<double>::infinity();
    row.verdict = "FAIL";
  }
  ResultRow(const ResultRow &) = delete;
  ResultRow &operator=(const ResultRow &) = delete;
  ~ResultRow() { CsvWriter().write(row); }
  void finish(double rel_l2, bool pass) {
    row.rel_l2 = rel_l2;
    row.verdict = pass ? "PASS" : "FAIL";
  }
};

//===----------------------------------------------------------------------===//
// Inputs and the CPU reference
//===----------------------------------------------------------------------===//

std::string case_shape(const Shape &s) {
  char buffer[96];
  std::snprintf(buffer, sizeof(buffer), "N1_C%lld_H%lld_W%lld_K%lld",
                static_cast<long long>(s.c), static_cast<long long>(s.h),
                static_cast<long long>(s.w), static_cast<long long>(s.k));
  return buffer;
}

std::string case_config(int k_rows, const Epilogue &e) {
  char buffer[192];
  std::snprintf(buffer, sizeof(buffer), "fixed:rows%d:random:bias%d:%s", k_rows,
                e.bias ? 1 : 0, act_name(e.act));
  std::string config = buffer;
  if (e.act == Act::kLeaky) {
    std::snprintf(buffer, sizeof(buffer), "%g", e.alpha);
    config += buffer;
  }
  if (e.residual) {
    std::snprintf(buffer, sizeof(buffer), ":res*%g:%s", e.scale,
                  act_name(e.post_act));
    config += buffer;
    if (e.post_act == Act::kLeaky) {
      std::snprintf(buffer, sizeof(buffer), "%g", e.post_alpha);
      config += buffer;
    }
  }
  return config;
}

// The tensors of one shape, shared by its epilogues, with the direct conv in
// fp64 (before the bias) and its conditioning sum |w| * |x|, the largest one
// of the outputs that share an input tile.
struct Problem {
  Shape s;
  std::vector<float> x, w, bias, residual;
  std::vector<double> conv, cond;
};

template <class Body> void parallel_for(int64_t count, Body &&body) {
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const int64_t workers = std::min<int64_t>(hw, count);
  if (workers <= 1) {
    for (int64_t i = 0; i < count; ++i)
      body(i);
    return;
  }
  std::vector<std::thread> pool;
  for (int64_t t = 0; t < workers; ++t)
    pool.emplace_back([&, t] {
      for (int64_t i = t; i < count; i += workers)
        body(i);
    });
  for (std::thread &t : pool)
    t.join();
}

// Uniform inputs in [-1, 1), filter in [-0.5, 0.5).
Problem make_problem(const Shape &s, uint64_t seed) {
  Problem p;
  p.s = s;
  const int64_t hw = s.h * s.w;
  p.x.resize(s.c * hw);
  p.w.resize(s.k * s.c * 9);
  p.bias.resize(s.k);
  p.residual.resize(s.k * hw);
  Rng rng(seed);
  for (float &v : p.x)
    v = static_cast<float>(rng.uniform());
  for (float &v : p.w)
    v = static_cast<float>(0.5 * rng.uniform());
  for (float &v : p.bias)
    v = static_cast<float>(0.25 * rng.uniform());
  for (float &v : p.residual)
    v = static_cast<float>(rng.uniform());

  p.conv.assign(s.k * hw, 0.0);
  p.cond.assign(s.k * hw, 0.0);
  parallel_for(s.k, [&](int64_t k) {
    double *out = &p.conv[k * hw];
    std::vector<double> cond(hw, 0.0);
    for (int64_t c = 0; c < s.c; ++c) {
      const float *xc = &p.x[c * hw];
      const float *g = &p.w[(k * s.c + c) * 9];
      for (int64_t i = 0; i < 3; ++i)
        for (int64_t j = 0; j < 3; ++j) {
          const double gv = g[i * 3 + j], ga = std::abs(gv);
          const int64_t h0 = std::max<int64_t>(0, 1 - i);
          const int64_t h1 = std::min<int64_t>(s.h, s.h + 1 - i);
          const int64_t w0 = std::max<int64_t>(0, 1 - j);
          const int64_t w1 = std::min<int64_t>(s.w, s.w + 1 - j);
          for (int64_t h = h0; h < h1; ++h) {
            const float *row = xc + (h + i - 1) * s.w + (j - 1);
            double *o = out + h * s.w;
            double *a = &cond[h * s.w];
            for (int64_t q = w0; q < w1; ++q) {
              o[q] += gv * row[q];
              a[q] += ga * std::abs(static_cast<double>(row[q]));
            }
          }
        }
    }
    for (int64_t q = 0; q < hw; ++q) {
      double nearby = 0.0;
      const int64_t qh = q / s.w, qw = q % s.w;
      for (int64_t i = std::max<int64_t>(qh - 2, 0);
           i <= std::min(qh + 2, s.h - 1); ++i)
        for (int64_t j = std::max<int64_t>(qw - 2, 0);
             j <= std::min(qw + 2, s.w - 1); ++j)
          nearby = std::max(nearby, cond[i * s.w + j]);
      p.cond[k * hw + q] = nearby;
    }
  });
  return p;
}

// ONNX Relu / LeakyRelu; a NaN stays a NaN and Relu(-inf) is 0.
double activate(double v, Act act, double alpha) {
  if (act == Act::kNone || std::isnan(v))
    return v;
  if (act == Act::kRelu)
    return v > 0.0 ? v : 0.0;
  return v < 0.0 ? v * alpha : v;
}

// The epilogue on the conv, as ONNX computes the fused graph; *tol receives
// the tolerance of each output.
std::vector<double> reference(const Problem &p, const Epilogue &e,
                              std::vector<double> *tol) {
  const int64_t hw = p.s.h * p.s.w;
  std::vector<double> y(p.conv.size());
  tol->assign(p.conv.size(), 0.0);
  for (int64_t k = 0; k < p.s.k; ++k)
    for (int64_t o = k * hw; o < (k + 1) * hw; ++o) {
      double v =
          activate(p.conv[o] + (e.bias ? p.bias[k] : 0.0), e.act, e.alpha);
      double cond = kCondTol * p.cond[o];
      // The rounding of the terms of the residual add.
      double terms = std::abs(v);
      if (e.residual) {
        v = v * e.scale + p.residual[o];
        terms = std::max({terms * std::abs(e.scale), std::abs(v),
                          std::abs(static_cast<double>(p.residual[o]))});
        v = activate(v, e.post_act, e.post_alpha);
        cond *= std::max(1.0, std::abs(static_cast<double>(e.scale)));
      }
      y[o] = v;
      (*tol)[o] = 2.0 * terms * 0x1.0p-23 + cond;
    }
  return y;
}

//===----------------------------------------------------------------------===//
// One case
//===----------------------------------------------------------------------===//

enum class Verdict { kPass, kFail, kSkip };

// Whether the GPU and the linked kernels have the instances: they are built
// for gfx115x, gfx117x and gfx120x, and the launcher returns -2 where they are
// missing.
bool instances_available(std::string *arch) {
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  hipDeviceProp_t props;
  HIP_CHECK(hipGetDeviceProperties(&props, device));
  *arch = props.gcnArchName;
  const size_t colon = arch->find(':');
  if (colon != std::string::npos)
    arch->resize(colon);
  for (const char *name :
       {"gfx1150", "gfx1151", "gfx1152", "gfx1153", "gfx1170", "gfx1171",
        "gfx1172", "gfx1200", "gfx1201"})
    if (*arch == name)
      return true;
  return false;
}

// A device copy of `host` between two NaN guards.
class Guarded {
public:
  explicit Guarded(const std::vector<float> &host)
      : count_(host.size()), d_((count_ + 2 * kGuard) * sizeof(float)) {
    std::vector<float> all(count_ + 2 * kGuard, kNaN);
    std::copy(host.begin(), host.end(), all.begin() + kGuard);
    HIP_CHECK(
        hipMemcpy(d_.get(), all.data(), d_.size(), hipMemcpyHostToDevice));
  }
  float *get() { return reinterpret_cast<float *>(d_.get()) + kGuard; }
  size_t bytes() const { return count_ * sizeof(float); }
  // The values; *intact is false when a guard was written.
  std::vector<float> read(bool *intact) {
    std::vector<float> all(count_ + 2 * kGuard);
    HIP_CHECK(
        hipMemcpy(all.data(), d_.get(), d_.size(), hipMemcpyDeviceToHost));
    for (size_t i = 0; i < kGuard; ++i)
      *intact =
          *intact && std::isnan(all[i]) && std::isnan(all[kGuard + count_ + i]);
    return {all.begin() + kGuard, all.end() - kGuard};
  }

private:
  size_t count_;
  DeviceBytes d_;
};

// The device tensors of a problem, with the store of one block shape.
struct DeviceProblem {
  Shape s;
  int k_rows;
  Guarded x, store, bias, residual, y;
  bool store_ok = false;

  DeviceProblem(const Problem &p, int rows, hipStream_t stream)
      : s(p.s), k_rows(rows), x(p.x),
        // The store starts as NaN: the transform must write every value, also
        // the zeros of the padded K rows.
        store(std::vector<float>(
            hip_winograd_f23_store_bytes_f32(p.s.k, p.s.c, rows) /
                sizeof(float),
            kNaN)),
        bias(p.bias), residual(p.residual),
        y(std::vector<float>(p.s.k * p.s.h * p.s.w, kUnwritten)) {
    Guarded w(p.w);
    const int status = hip_winograd_f23_weight_transform_f32(
        stream, w.get(), store.get(), s.k, s.c, rows);
    HIP_CHECK(hipStreamSynchronize(stream));
    bool intact = true;
    const std::vector<float> u = store.read(&intact);
    store_ok =
        status == 0 && intact &&
        std::none_of(u.begin(), u.end(), [](float v) { return std::isnan(v); });
  }

  int launch_on(const Epilogue &e, hipStream_t stream, const void *x_,
                const void *store_, const void *bias_, const void *residual_) {
    const float alpha = e.act == Act::kLeaky ? e.alpha : 0.0f;
    const float alpha2 = e.post_act == Act::kNone    ? 1.0f
                         : e.post_act == Act::kLeaky ? e.post_alpha
                                                     : 0.0f;
    return hip_winograd_f23_conv_f32(
        stream, x_, store_, bias_, residual_, y.get(), 1, s.c, s.h, s.w, s.k,
        e.act != Act::kNone, alpha, e.scale, alpha2, k_rows, 0);
  }
  int launch(const Epilogue &e, hipStream_t stream) {
    return launch_on(e, stream, x.get(), store.get(),
                     e.bias ? bias.get() : nullptr,
                     e.residual ? residual.get() : nullptr);
  }
  // Launches with the output reset and returns it.
  std::vector<float> run(const Epilogue &e, hipStream_t stream, int *status,
                         bool *intact) {
    const std::vector<float> fill(s.k * s.h * s.w, kUnwritten);
    HIP_CHECK(
        hipMemcpy(y.get(), fill.data(), y.bytes(), hipMemcpyHostToDevice));
    *status = launch(e, stream);
    HIP_CHECK(hipStreamSynchronize(stream));
    return y.read(intact);
  }
};

Verdict run_case(const Problem &p, DeviceProblem *d, const Epilogue &e,
                 hipStream_t stream) {
  const Shape &s = p.s;
  const std::string name = case_shape(s);
  const std::string config = case_config(d->k_rows, e);
  hipdnn_ep_test::timing::CaseScope timing_case(kLeaf, name,
                                                "hip_winograd_f23_conv_f32");
  ResultRow result(name, config);

  std::vector<double> tol;
  const std::vector<double> want = reference(p, e, &tol);
  int status = 0;
  bool intact = true;
  const std::vector<float> got = d->run(e, stream, &status, &intact);
  if (status != 0) {
    std::cout << "FAIL launch status=" << status << " shape=" << name << ' '
              << config << '\n';
    return Verdict::kFail;
  }

  int64_t bad = 0, first_bad = -1;
  double max_ratio = 0.0, err_sq = 0.0, ref_sq = 0.0;
  for (size_t i = 0; i < want.size(); ++i) {
    const double diff = std::abs(got[i] - want[i]);
    if (!(diff <= tol[i])) { // also a NaN
      if (bad++ == 0)
        first_bad = static_cast<int64_t>(i);
      continue;
    }
    if (tol[i] > 0.0)
      max_ratio = std::max(max_ratio, diff / tol[i]);
    err_sq += diff * diff;
    ref_sq += want[i] * want[i];
  }
  const double rel_l2 =
      ref_sq > 0.0 ? std::sqrt(err_sq / ref_sq) : (err_sq > 0.0 ? 1.0 : 0.0);
  const bool pass = bad == 0 && rel_l2 <= kRelL2Limit && intact && d->store_ok;
  std::cout << (pass ? "PASS" : "FAIL") << " relL2=" << rel_l2
            << " tolUsed=" << max_ratio << " shape=" << name << ' ' << config
            << " bad=" << bad << " guards=" << (intact ? "ok" : "BAD")
            << " store=" << (d->store_ok ? "ok" : "BAD");
  if (first_bad >= 0)
    std::cout << " first=" << first_bad << " got=" << got[first_bad]
              << " want=" << want[first_bad];
  std::cout << '\n';
  result.finish(rel_l2, pass);
  // Timed after the check, so the timed launches never feed the comparison.
  if (pass && s.k * s.h * s.w * s.c * 9 >= kMinTimedWork) {
    ColdCopies copies(
        {{d->x.get(), d->x.bytes()},
         {d->store.get(), d->store.bytes()},
         {d->bias.get(), e.bias ? d->bias.bytes() : 0},
         {d->residual.get(), e.residual ? d->residual.bytes() : 0}});
    result.row.time_ms = rotated_mean_ms(stream, copies, [&](int copy) {
      return d->launch_on(e, stream, copies.part(copy, 0), copies.part(copy, 1),
                          e.bias ? copies.part(copy, 2) : nullptr,
                          e.residual ? copies.part(copy, 3) : nullptr);
    });
  }
  return pass ? Verdict::kPass : Verdict::kFail;
}

bool report(const std::string &what, bool pass) {
  std::cout << (pass ? "PASS " : "FAIL ") << what << '\n';
  return pass;
}

bool same_bits(const std::vector<float> &a, const std::vector<float> &b) {
  return a.size() == b.size() &&
         std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// The block shape changes no bit, so it can be chosen by speed alone. Most of
// the images end inside a group's tiles, and one group covers several rows of
// the narrow ones.
bool run_bit_identity(hipStream_t stream) {
  const Epilogue e = {true, Act::kLeaky, 0.1f, true, 0.5f, Act::kRelu, 0.f};
  bool ok = true;
  for (const Shape &s : {Shape{48, 38, 44, 72, 1}, Shape{16, 6, 130, 33, 1},
                         Shape{8, 18, 18, 40, 1}, Shape{24, 100, 6, 80, 1},
                         Shape{8, 64, 4, 65, 1}, Shape{8, 20, 26, 136, 1}}) {
    const Problem p = make_problem(s, 21);
    std::vector<float> first;
    for (int rows : {64, 32, 80, 0}) { // 0: the rule
      DeviceProblem d(p, rows, stream);
      int status = 0;
      bool intact = true;
      const std::vector<float> y = d.run(e, stream, &status, &intact);
      if (first.empty())
        first = y;
      ok = report("bits " + case_shape(s) + " rows" + std::to_string(rows),
                  status == 0 && intact && d.store_ok && same_bits(y, first)) &&
           ok;
    }
  }
  return ok;
}

// Non-finite values on a zero input and filter, where the result is the
// epilogue's alone, and one non-finite input value.
bool run_special(hipStream_t stream) {
  const Shape s = {8, 12, 20, 40, 1};
  Problem p = make_problem(s, 31);
  const std::vector<float> x = p.x, w = p.w;
  std::fill(p.x.begin(), p.x.end(), 0.0f);
  std::fill(p.w.begin(), p.w.end(), 0.0f);
  const float values[4] = {-kInf, kInf, kNaN, -1.0f};
  for (int64_t k = 0; k < s.k; ++k)
    p.bias[k] = values[k % 4];
  bool ok = true;
  const int64_t hw = s.h * s.w;
  for (int rows : {64, 32, 80}) {
    const std::string tag = " rows" + std::to_string(rows);
    int status = 0;
    bool intact = true;
    {
      DeviceProblem d(p, rows, stream);
      const Epilogue relu = {true, Act::kRelu, 0.f, false,
                             1.f,  Act::kNone, 0.f};
      std::vector<float> y = d.run(relu, stream, &status, &intact);
      bool pass = status == 0 && intact;
      for (int64_t i = 0; i < s.k * hw; ++i) {
        const float b = values[i / hw % 4];
        pass = pass && (std::isnan(b) ? std::isnan(y[i])
                                      : y[i] == (b > 0.0f ? b : 0.0f));
      }
      ok = report("relu of -inf, inf, NaN" + tag, pass) && ok;
      const Epilogue leaky = {true, Act::kLeaky, 0.5f, false,
                              1.f,  Act::kNone,  0.f};
      y = d.run(leaky, stream, &status, &intact);
      pass = status == 0 && intact;
      for (int64_t i = 0; i < s.k * hw; ++i) {
        const float b = values[i / hw % 4];
        pass = pass && (std::isnan(b) ? std::isnan(y[i])
                                      : y[i] == (b > 0.0f ? b : 0.5f * b));
      }
      ok = report("leaky relu of -inf, inf, NaN" + tag, pass) && ok;
    }
    // An infinite input makes only outputs of tiles that read it non-finite.
    // At the corners and next to the edges, tiles that do not read the value
    // still load it: a tile at the edge loads a row or a column of the image
    // in place of each one outside, and has to drop it, not multiply it by 0.
    const int64_t places[][2] = {
        {5, 9}, {0, 0}, {s.h - 1, s.w - 1}, {0, 3}, {s.h - 1, s.w - 4}};
    for (const auto &[row, column] : places) {
      Problem q = p;
      q.x = x;
      q.w = w;
      q.x[3 * hw + row * s.w + column] = kInf;
      DeviceProblem d(q, rows, stream);
      const Epilogue plain = {false, Act::kNone, 0.f, false,
                              1.f,   Act::kNone, 0.f};
      const std::vector<float> y = d.run(plain, stream, &status, &intact);
      bool pass = status == 0 && intact, hit = true;
      for (int64_t i = 0; i < s.k * hw; ++i) {
        const int64_t h = i % hw / s.w, c = i % s.w;
        // The input tile of an output tile spans one more row and column on
        // each side.
        const bool reads = row >= h / 2 * 2 - 1 && row <= h / 2 * 2 + 2 &&
                           column >= c / 2 * 2 - 1 && column <= c / 2 * 2 + 2;
        if (!reads)
          pass = pass && std::isfinite(y[i]) && y[i] != kUnwritten;
        if (h == row && c == column)
          hit = hit && !std::isfinite(y[i]);
      }
      ok = report("one infinite input at " + std::to_string(row) + "," +
                      std::to_string(column) + tag,
                  pass && hit) &&
           ok;
    }
  }
  return ok;
}

// More work groups than fit in 16 bits. The rows are constant, so that the
// reference is known: a filter of g[1][1] = 1 copies the channel.
bool run_many_groups(hipStream_t stream) {
  const Shape s = {8, 2048, 4224, 1, 3};
  Problem p;
  p.s = s;
  p.x.resize(s.c * s.h * s.w);
  for (size_t i = 0; i < p.x.size(); ++i)
    p.x[i] = static_cast<float>(i % 65521);
  p.w.assign(s.k * s.c * 9, 0.0f);
  p.w[5 * 9 + 4] = 1.0f;
  p.bias.assign(1, 0.0f);
  p.residual.assign(1, 0.0f);
  DeviceProblem d(p, 64, stream);
  const Epilogue plain = {false, Act::kNone, 0.f, false, 1.f, Act::kNone, 0.f};
  int status = 0;
  bool intact = true;
  const std::vector<float> y = d.run(plain, stream, &status, &intact);
  // Integers of this size are exact in every sum of the transforms.
  const bool pass = status == 0 && intact &&
                    std::equal(y.begin(), y.end(), p.x.begin() + 5 * s.h * s.w);
  return report("more than 65535 work groups", pass);
}

// The launcher's argument contract. No kernel runs.
bool run_contract(hipStream_t stream) {
  DeviceBytes d(4096);
  char *p = d.get();
  auto call = [&](const void *x, const void *store, int64_t n, int64_t c,
                  int64_t h, int64_t w, int k_rows, int width) {
    return hip_winograd_f23_conv_f32(stream, x, store, nullptr, nullptr, p, n,
                                     c, h, w, 8, 0, 0.f, 1.f, 1.f, k_rows,
                                     width);
  };
  struct Check {
    const char *what;
    int64_t got, want;
  } checks[] = {
      {"null input", call(nullptr, p, 1, 8, 4, 4, 0, 0), -1},
      {"null store", call(p, nullptr, 1, 8, 4, 4, 0, 0), -1},
      {"store off 16-byte alignment", call(p, p + 8, 1, 8, 4, 4, 0, 0), -1},
      {"48 K rows", call(p, p, 1, 8, 4, 4, 48, 0), -1},
      {"block width 8", call(p, p, 1, 8, 4, 4, 0, 8), -1},
      {"N = 2", call(p, p, 2, 8, 4, 4, 0, 0), -3},
      {"C = 12", call(p, p, 1, 12, 4, 4, 0, 0), -3},
      {"odd H", call(p, p, 1, 8, 5, 4, 0, 0), -3},
      {"odd W", call(p, p, 1, 8, 4, 5, 0, 0), -3},
      {"W = 2", call(p, p, 1, 8, 4, 2, 0, 0), -3},
      {"2^27 pixels", call(p, p, 1, 8, 1 << 14, 1 << 13, 0, 0), -3},
      {"store bytes, 64 rows", hip_winograd_f23_store_bytes_f32(65, 8, 64),
       64 * 128 * 8},
      {"store bytes, 32 rows", hip_winograd_f23_store_bytes_f32(65, 8, 32),
       64 * 96 * 8},
      {"store bytes, 80 rows", hip_winograd_f23_store_bytes_f32(81, 8, 80),
       64 * 160 * 8},
      {"store bytes, rule, 80 rows", hip_winograd_f23_store_bytes_f32(72, 8, 0),
       64 * 80 * 8},
      {"store bytes, rule, 32 rows", hip_winograd_f23_store_bytes_f32(90, 8, 0),
       64 * 96 * 8},
      {"store bytes, rule, 64 rows",
       hip_winograd_f23_store_bytes_f32(336, 8, 0), 64 * 384 * 8},
      {"store bytes, K = 0", hip_winograd_f23_store_bytes_f32(0, 8, 0), -1},
      {"transform of a null filter",
       hip_winograd_f23_weight_transform_f32(stream, nullptr, p, 8, 8, 0), -1},
  };
  HIP_CHECK(hipStreamSynchronize(stream));
  bool ok = true;
  for (const Check &c : checks) {
    const bool pass = c.got == c.want;
    std::cout << (pass ? "PASS" : "FAIL") << " contract " << c.what
              << " status=" << c.got << " want=" << c.want << '\n';
    ok = ok && pass;
  }
  return ok;
}

struct Tally {
  int pass = 0, fail = 0, skip = 0;
  void add(Verdict v) {
    (v == Verdict::kPass ? pass : v == Verdict::kFail ? fail : skip)++;
  }
  void add(bool ok) { add(ok ? Verdict::kPass : Verdict::kFail); }
};

struct Options {
  int coverage = 3;
  // One explicit case (make test_custom): --c --h --w --k.
  bool custom = false;
  Shape shape = {0, 0, 0, 0, 1};
  Epilogue epilogue = {true, Act::kNone, 0.1f, false, 1.f, Act::kNone, 0.1f};
  int k_rows = 0; // 0: the launcher's rule
};

void usage(const char *exe) {
  std::cerr << "usage: " << exe << " [--coverage 1|2|3]\n"
            << "       " << exe
            << " --c C --h H --w W --k K [--bias 0|1]"
               " [--act none|relu|leaky] [--alpha A] [--residual 0|1]"
               " [--scale S] [--post-act none|relu|leaky] [--post-alpha A]"
               " [--k-rows 0|32|64|80]\n";
}

bool parse_act(const std::string &value, Act *act) {
  if (value == "none")
    *act = Act::kNone;
  else if (value == "relu")
    *act = Act::kRelu;
  else if (value == "leaky")
    *act = Act::kLeaky;
  else
    return false;
  return true;
}

bool parse_bool(const std::string &value, bool *out) {
  if (value != "0" && value != "1")
    return false;
  *out = value == "1";
  return true;
}

bool parse_float(const std::string &value, float *out) {
  char *end = nullptr;
  *out = std::strtof(value.c_str(), &end);
  return end != value.c_str() && *end == '\0' && std::isfinite(*out);
}

// Returns false on an unknown, repeated, incomplete or unsupported argument.
bool parse_options(int argc, char **argv, Options *o) {
  std::vector<std::string> seen;
  int64_t *dims[] = {&o->shape.c, &o->shape.h, &o->shape.w, &o->shape.k};
  const char *dim_flags[] = {"--c", "--h", "--w", "--k"};
  bool have_dim[4] = {false, false, false, false};
  Epilogue &e = o->epilogue;
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (std::find(seen.begin(), seen.end(), argument) != seen.end())
      return false;
    seen.push_back(argument);
    if (i + 1 >= argc)
      return false;
    const std::string value = argv[++i];
    if (argument == "--coverage") {
      o->coverage = std::atoi(value.c_str());
      continue;
    }
    o->custom = true;
    bool matched = false;
    for (int d = 0; d < 4; ++d)
      if (argument == dim_flags[d]) {
        char *end = nullptr;
        *dims[d] = std::strtoll(value.c_str(), &end, 10);
        if (end == value.c_str() || *end != '\0')
          return false;
        have_dim[d] = matched = true;
      }
    if (matched)
      continue;
    bool ok = true;
    if (argument == "--bias") {
      ok = parse_bool(value, &e.bias);
    } else if (argument == "--act") {
      ok = parse_act(value, &e.act);
    } else if (argument == "--alpha") {
      ok = parse_float(value, &e.alpha) && e.alpha <= 1.0f;
    } else if (argument == "--residual") {
      ok = parse_bool(value, &e.residual);
    } else if (argument == "--scale") {
      ok = parse_float(value, &e.scale);
    } else if (argument == "--post-act") {
      ok = parse_act(value, &e.post_act);
    } else if (argument == "--post-alpha") {
      ok = parse_float(value, &e.post_alpha) && e.post_alpha <= 1.0f;
    } else if (argument == "--k-rows") {
      ok = value == "0" || value == "32" || value == "64" || value == "80";
      o->k_rows = std::atoi(value.c_str());
    } else {
      ok = false;
    }
    if (!ok)
      return false;
  }
  if (o->coverage < 1 || o->coverage > 3)
    return false;
  if (!o->custom)
    return true;
  const Shape &s = o->shape;
  // The shapes the launcher takes (it returns -3 for others).
  return have_dim[0] && have_dim[1] && have_dim[2] && have_dim[3] && s.c >= 8 &&
         s.c % 8 == 0 && s.c <= 65536 && s.k >= 1 && s.k <= 65536 && s.h >= 2 &&
         s.h % 2 == 0 && s.w >= 4 && s.w % 2 == 0 && s.h <= 65536 &&
         s.w <= 65536 && s.h * s.w < (int64_t(1) << 27);
}

} // namespace

int main(int argc, char **argv) try {
  Options options;
  if (!parse_options(argc, argv, &options)) {
    usage(argv[0]);
    return 2;
  }
  const int coverage = options.coverage;
  std::string arch;
  const bool supported = instances_available(&arch);
  std::cout << "winograd_conv fp32 coverage=" << coverage << " device=" << arch
            << (supported ? "" : " (unsupported: every case is skipped)")
            << '\n';
  hipdnn_ep_test::timing::printTimingMode();

  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  Tally tally;
  if (!supported) {
    std::cout << "SKIP (no fp32 Winograd instances for this GPU)\n";
    tally.add(Verdict::kSkip);
  } else if (options.custom) {
    const Problem p = make_problem(options.shape, 1);
    DeviceProblem d(p, options.k_rows, stream);
    tally.add(run_case(p, &d, options.epilogue, stream));
  } else {
    int shapes = 0;
    for (const Shape &shape : kShapes)
      shapes += shape.min_coverage <= coverage;
    std::cout << "coverage=" << coverage << " -> running " << shapes
              << " typical shape(s) x "
              << sizeof(kEpilogues) / sizeof(kEpilogues[0])
              << " epilogue(s) x 3 block shapes, plus the bit-identity,"
                 " non-finite and contract cases\n";
    uint64_t seed = 0;
    for (const Shape &shape : kShapes) {
      ++seed;
      if (shape.min_coverage > coverage)
        continue;
      const Problem p = make_problem(shape, seed);
      for (int rows : {64, 32, 80}) {
        DeviceProblem d(p, rows, stream);
        for (const Epilogue &e : kEpilogues)
          tally.add(run_case(p, &d, e, stream));
      }
    }
    tally.add(run_bit_identity(stream));
    tally.add(run_special(stream));
    if (coverage == 3)
      tally.add(run_many_groups(stream));
    tally.add(run_contract(stream));
  }
  HIP_CHECK(hipStreamDestroy(stream));

  std::cout << "cases: " << tally.pass << " passed, " << tally.fail
            << " failed, " << tally.skip << " skipped\n";
  std::cout << (tally.fail == 0 ? "ALL PASS" : "SOME FAIL") << '\n';
  return tally.fail == 0 ? 0 : 1;
} catch (const std::exception &error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 2;
}
