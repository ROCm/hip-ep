/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Standalone unit test for the Winograd F(2x2, 3x3) fp16 conv
 * (hip_winograd_f23_weight_transform_f16 + hip_winograd_f23_conv_f16): 3x3,
 * stride 1, pad 1, NCHW, fp16 input, filter and output, against a CPU fp64
 * direct conv computed from the rounded inputs.
 *
 * Every shape runs every fused epilogue (bias, ReLU, LeakyRelu, and the
 * residual tail conv -> act -> * scale -> + residual -> act) with the 4-wave
 * and the 8-wave configuration, so that every compiled instance runs: general,
 * shape class, shape class with C % 16 == 0, residual and residual with
 * C % 16 == 0. A case's config is the instance the launcher reports for it,
 * and the suite fails if a compiled instance did not run. Each case launches
 * twice with different values in the input guard bytes and checks that the
 * two outputs are bitwise identical.
 *
 * Every case that passes and is large enough is timed with the shared UT timer
 * on rotated copies of its inputs. --n --c --h --w --k (with the optional
 * epilogue and configuration flags) run one given case through the same check
 * and timer. On a GPU without Winograd instances every case prints SKIP.
 */

#include "hip_custom_kernels.h"

#include "../../common/hip_adaptive_timing.h"

#include <hip/hip_fp16.h>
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

constexpr const char *kLeaf = "winograd_conv/Xfp16_Wfp16_Yfp16";

// Bytes after the output, the filter store and the bias that no kernel may
// write (kFillByte) and whose value no kernel may use.
constexpr size_t kGuardBytes = 64;
constexpr unsigned char kFillByte = 0x7f;
// The input guard holds these fp16 values on the two launches of a case: a
// NaN and the largest finite value. The kernel may read the guard; neither
// may reach the output.
constexpr uint16_t kGuardNaN = 0x7e00;
constexpr uint16_t kGuardMax = 0x7bff;
// A case below this many multiply-adds takes a few microseconds, too short
// for the event timer on some HIP runtimes: it is checked but not timed.
constexpr int64_t kMinTimedWork = int64_t(1) << 26;

// Tolerance per output: 2 fp16 ulps of the value (the one rounding to half)
// plus kCondTol times the conditioning sum |w| * |x| (+ |bias|) of the conv
// (the largest one of the outputs up to two rows and columns away, which
// share its input tile), scaled as the epilogue scales it. Both Winograd
// transforms round to fp16 (about 2^-11 relative, on sums of up to four inputs
// and 4.5 weights); the products accumulate in fp32. The largest error measured
// over the suite is under half of this tolerance. The relative L2 error of a
// case must also be below kRelL2Limit, the repository's fp16 limit.
constexpr double kCondTol = 2e-3;
constexpr double kRelL2Limit = 1e-2;

struct Shape {
  int64_t n, c, h, w, k;
  int min_coverage;
};

// The typical shapes. COVERAGE thins this list only.
constexpr Shape kShapes[] = {
    {1, 16, 6, 6, 16, 1},     // one whole channel block and K block
    {1, 3, 8, 8, 8, 1},       // first conv: odd C < 16, half K block
    {1, 17, 10, 12, 24, 1},   // odd C > 16 (C padding), K % 16 == 8
    {2, 24, 7, 9, 20, 1},     // odd H and W, C % 16 != 0, K % 8 != 0, N = 2
    {1, 32, 16, 16, 32, 1},   // whole blocks, more than one tile group
    {1, 32, 8, 8, 48, 1},     // 2 C blocks, 3 K blocks: the store's order
    {1, 40, 5, 5, 13, 2},     // odd K, odd square
    {3, 64, 14, 14, 64, 2},   // N = 3
    {1, 48, 1, 1, 16, 2},     // H = W = 1: one partial tile
    {1, 16, 2, 34, 8, 2},     // one tile row
    {1, 64, 64, 64, 64, 2},   // super-resolution trunk
    {1, 128, 56, 56, 128, 3}, // ResNet stage
    {1, 256, 28, 28, 256, 3}, // ResNet stage
    {1, 1280, 8, 8, 1280, 3}, // N * C * K >= 1.5M: the rule picks 8 waves
    {1, 64, 180, 320, 64, 3}, // super-resolution trunk, 180x320 frame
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
  bool shape_class; // allow the shape-class instance
};

constexpr Epilogue kEpilogues[] = {
    {false, Act::kNone, 0.f, false, 1.f, Act::kNone, 0.f, true},
    {true, Act::kNone, 0.f, false, 1.f, Act::kNone, 0.f, true},
    {true, Act::kRelu, 0.f, false, 1.f, Act::kNone, 0.f, true},
    {true, Act::kLeaky, 0.1f, false, 1.f, Act::kNone, 0.f, true},
    {false, Act::kRelu, 0.f, false, 1.f, Act::kNone, 0.f, true},
    // The general instance with a bias and an activation on a class shape.
    {true, Act::kRelu, 0.f, false, 1.f, Act::kNone, 0.f, false},
    {true, Act::kNone, 0.f, true, 1.f, Act::kNone, 0.f, true},
    {true, Act::kRelu, 0.f, true, 0.5f, Act::kRelu, 0.f, true},
    {true, Act::kLeaky, 0.2f, true, 1.f, Act::kLeaky, 0.1f, true},
};

// The input and filter values of a case.
enum class Inputs {
  kRandom,     // uniform inputs in [-1, 1), filter in [-0.5, 0.5)
  kLargeInput, // inputs up to +-16000, filter +-1e-3: the largest inputs
               // whose sums of four stay inside the fp16 range (65504 / 4)
  kOuterLarge, // 16000 * outer([1, 0, -1, 0], [1, 0, -1, 0]) at (1, 1) of
               // every channel, filter 0 but g[0][0] = 1e-4: the transformed
               // input is 64000, the conv 25.6 at y[2][2]
  kNegInfBias, // zero input and filter, a -inf bias on the even k
};

const char *inputs_name(Inputs i) {
  switch (i) {
  case Inputs::kRandom:
    return "random";
  case Inputs::kLargeInput:
    return "large";
  case Inputs::kOuterLarge:
    return "outer16000";
  case Inputs::kNegInfBias:
    return "neginf-bias";
  }
  return "?";
}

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

__half to_half(double v) { return __float2half(static_cast<float>(v)); }
double from_half(__half v) { return __half2float(v); }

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
      "hip_winograd_f23_conv_f16");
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
// The configuration that runs
//===----------------------------------------------------------------------===//

// The compiler's rule (pickWinogradInstance,
// lib/Dialect/Hip/Transforms/WinogradKernel.cpp):
// 4 waves, 8 when N * C * K >= 1.5M; always fold-at-end and the T store.
int rule_waves(const Shape &s) { return s.n * s.c * s.k >= 1500000 ? 8 : 4; }

// The shape class of the class and residual instances
// (hip_winograd_shape_class, hip/winograd/winograd_conv.h).
bool shape_class(const Shape &s, bool bias) {
  return bias && s.h % 2 == 0 && s.w % 2 == 0 && s.k % 8 == 0 &&
         static_cast<uint64_t>(s.n) * s.k * s.h * s.w * 2 < (uint64_t{1} << 32);
}

// One compiled instance: the configuration and the kind, as
// hip_winograd_f23_conv_f16_last_config returns them.
struct Instance {
  int waves, fold_at_end, full_transform, kind;
  bool operator==(const Instance &o) const {
    return waves == o.waves && fold_at_end == o.fold_at_end &&
           full_transform == o.full_transform && kind == o.kind;
  }
};

enum : int { kGeneral, kClass, kClassC16, kRes, kResC16, kKindCount };
constexpr const char *kKindNames[kKindCount] = {"general", "class", "class_c16",
                                                "res", "res_c16"};

// The instances a library with Winograd code has (the tables of
// winograd_conv_nw4.hip and winograd_conv_nw8.hip). The suite must launch
// every one of them.
constexpr Instance kCompiled[] = {
    {4, 1, 0, kGeneral},  {4, 1, 0, kClass},  {4, 1, 0, kClassC16},
    {4, 1, 0, kRes},      {4, 1, 0, kResC16}, {8, 1, 0, kGeneral},
    {8, 1, 0, kClassC16}, {8, 1, 0, kResC16},
};

// The instance the launcher's documented rule gives these arguments
// (hip_custom_kernels.h): the test's expectation. The row's config is the
// instance the launcher reports (read_instance); a case fails when the two
// differ.
Instance expected_instance(const Shape &s, const Epilogue &e, int waves) {
  const bool c16 = s.c % 16 == 0;
  if (e.residual) {
    // 8 waves has the residual instance for C % 16 == 0 only; the launcher
    // falls back to the 4-wave one.
    return {waves == 8 && !c16 ? 4 : waves, 1, 0, c16 ? kResC16 : kRes};
  }
  if (e.shape_class && shape_class(s, e.bias)) {
    if (c16)
      return {waves, 1, 0, kClassC16};
    if (waves == 4)
      return {waves, 1, 0, kClass};
  }
  return {waves, 1, 0, kGeneral};
}

// The instance the last launch on this thread ran, from the launcher.
bool read_instance(Instance *in) {
  return hip_winograd_f23_conv_f16_last_config(&in->waves, &in->fold_at_end,
                                               &in->full_transform,
                                               &in->kind) == 0 &&
         in->kind >= 0 && in->kind < kKindCount;
}

std::string instance_name(const Instance &in) {
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "nw%d:fe%d:ft%d:%s", in.waves,
                in.fold_at_end, in.full_transform, kKindNames[in.kind]);
  return buffer;
}

std::string case_shape(const Shape &s) {
  char buffer[96];
  std::snprintf(buffer, sizeof(buffer), "N%lld_C%lld_H%lld_W%lld_K%lld",
                static_cast<long long>(s.n), static_cast<long long>(s.c),
                static_cast<long long>(s.h), static_cast<long long>(s.w),
                static_cast<long long>(s.k));
  return buffer;
}

std::string case_config(const Instance &in, const Epilogue &e, Inputs inputs) {
  char buffer[192];
  std::snprintf(buffer, sizeof(buffer), "fixed:%s:%s:bias%d:%s",
                instance_name(in).c_str(), inputs_name(inputs), e.bias ? 1 : 0,
                act_name(e.act));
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

//===----------------------------------------------------------------------===//
// Inputs and the CPU reference
//===----------------------------------------------------------------------===//

// The tensors of one (shape, inputs) pair, shared by its epilogues, with the
// direct conv of the rounded values in fp64 (before the bias) and its
// conditioning sum |w| * |x|.
struct Problem {
  Shape s;
  Inputs inputs;
  std::vector<__half> x, w, bias, residual;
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

Problem make_problem(const Shape &s, Inputs inputs, uint64_t seed) {
  Problem p;
  p.s = s;
  p.inputs = inputs;
  const int64_t hw = s.h * s.w;
  p.x.resize(s.n * s.c * hw);
  p.w.resize(s.k * s.c * 9);
  p.bias.resize(s.k);
  p.residual.resize(s.n * s.k * hw);
  Rng rng(seed);
  switch (inputs) {
  case Inputs::kRandom:
    for (__half &v : p.x)
      v = to_half(rng.uniform());
    for (__half &v : p.w)
      v = to_half(0.5 * rng.uniform());
    break;
  case Inputs::kLargeInput:
    for (__half &v : p.x)
      v = to_half(16000.0 * rng.uniform());
    for (__half &v : p.w)
      v = to_half(1e-3 * rng.uniform());
    break;
  case Inputs::kOuterLarge: {
    const double pattern[4] = {1.0, 0.0, -1.0, 0.0};
    for (__half &v : p.x)
      v = to_half(0.0);
    for (__half &v : p.w)
      v = to_half(0.0);
    for (int64_t n = 0; n < s.n; ++n)
      for (int64_t c = 0; c < s.c; ++c)
        for (int64_t i = 0; i < 4 && 1 + i < s.h; ++i)
          for (int64_t j = 0; j < 4 && 1 + j < s.w; ++j)
            p.x[((n * s.c + c) * s.h + 1 + i) * s.w + 1 + j] =
                to_half(16000.0 * pattern[i] * pattern[j]);
    for (int64_t kc = 0; kc < s.k * s.c; ++kc)
      p.w[kc * 9] = to_half(1e-4);
    break;
  }
  case Inputs::kNegInfBias:
    for (__half &v : p.x)
      v = to_half(0.0);
    for (__half &v : p.w)
      v = to_half(0.0);
    break;
  }
  for (int64_t k = 0; k < s.k; ++k) {
    p.bias[k] = to_half(0.25 * rng.uniform());
    if (inputs == Inputs::kNegInfBias && k % 2 == 0)
      p.bias[k] = to_half(-std::numeric_limits<double>::infinity());
  }
  for (__half &v : p.residual)
    v = to_half(rng.uniform());

  std::vector<double> x(p.x.size()), w(p.w.size());
  for (size_t i = 0; i < x.size(); ++i)
    x[i] = from_half(p.x[i]);
  for (size_t i = 0; i < w.size(); ++i)
    w[i] = from_half(p.w[i]);
  p.conv.assign(s.n * s.k * hw, 0.0);
  p.cond.assign(s.n * s.k * hw, 0.0);
  // Threads over (n, k): each owns its output planes.
  parallel_for(s.n * s.k, [&](int64_t nk) {
    const int64_t n = nk / s.k, k = nk % s.k;
    double *out = &p.conv[nk * hw];
    double *cond = &p.cond[nk * hw];
    for (int64_t c = 0; c < s.c; ++c) {
      const double *xc = &x[(n * s.c + c) * hw];
      const double *g = &w[(k * s.c + c) * 9];
      for (int64_t i = 0; i < 3; ++i)
        for (int64_t j = 0; j < 3; ++j) {
          const double gv = g[i * 3 + j];
          if (gv == 0.0)
            continue;
          const double ga = std::abs(gv);
          const int64_t h0 = std::max<int64_t>(0, 1 - i);
          const int64_t h1 = std::min<int64_t>(s.h, s.h + 1 - i);
          const int64_t w0 = std::max<int64_t>(0, 1 - j);
          const int64_t w1 = std::min<int64_t>(s.w, s.w + 1 - j);
          for (int64_t h = h0; h < h1; ++h) {
            const double *row = xc + (h + i - 1) * s.w + (j - 1);
            double *o = out + h * s.w;
            double *a = cond + h * s.w;
            for (int64_t q = w0; q < w1; ++q) {
              o[q] += gv * row[q];
              a[q] += ga * std::abs(row[q]);
            }
          }
        }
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
  const Shape &s = p.s;
  const int64_t hw = s.h * s.w;
  std::vector<double> y(p.conv.size());
  tol->assign(p.conv.size(), 0.0);
  for (int64_t n = 0; n < s.n; ++n)
    for (int64_t k = 0; k < s.k; ++k) {
      const double b = e.bias ? from_half(p.bias[k]) : 0.0;
      for (int64_t q = 0; q < hw; ++q) {
        const int64_t o = (n * s.k + k) * hw + q;
        double v = activate(p.conv[o] + b, e.act, e.alpha);
        // The transforms mix the 4x4 input tile of an output's 2x2 tile, so
        // an output's error follows the largest conditioning sum of the
        // outputs up to two rows and columns away, not only its own.
        double nearby_cond = 0.0;
        const int64_t qh = q / s.w, qw = q % s.w;
        for (int64_t i = std::max<int64_t>(qh - 2, 0);
             i <= std::min(qh + 2, s.h - 1); ++i)
          for (int64_t j = std::max<int64_t>(qw - 2, 0);
               j <= std::min(qw + 2, s.w - 1); ++j)
            nearby_cond = std::max(nearby_cond, p.cond[o - q + i * s.w + j]);
        double cond = kCondTol * nearby_cond;
        if (e.residual) {
          v = v * e.scale + from_half(p.residual[o]);
          v = activate(v, e.post_act, e.post_alpha);
          cond *= std::abs(e.scale);
        }
        y[o] = v;
        const double ulp = std::isfinite(v)
                               ? std::max(std::abs(v) * 0x1.0p-10, 0x1.0p-24)
                               : 0.0;
        (*tol)[o] = 2.0 * ulp + cond;
      }
    }
  return y;
}

//===----------------------------------------------------------------------===//
// One case
//===----------------------------------------------------------------------===//

enum class Verdict { kPass, kFail, kSkip };

// Whether the GPU has Winograd instances: gfx1151 in the gfx11 series (the
// instances of a gfx1151 or gfx11-generic build are compiled for gfx1151
// alone), gfx1170-gfx1172 (built with the gfx12 WMMA format) and gfx12.
bool device_supported(std::string *arch) {
  int device = 0;
  HIP_CHECK(hipGetDevice(&device));
  hipDeviceProp_t props;
  HIP_CHECK(hipGetDeviceProperties(&props, device));
  *arch = props.gcnArchName;
  const size_t colon = arch->find(':');
  if (colon != std::string::npos)
    arch->resize(colon);
  return *arch == "gfx1151" || *arch == "gfx1170" || *arch == "gfx1171" ||
         *arch == "gfx1172" || arch->rfind("gfx12", 0) == 0;
}

// Whether the linked kernels have Winograd instances (a slice for another
// arch is built without them, and its launcher returns -2).
bool library_has_instances() {
  int waves = 0, fe = 0, ft = 0, kind = 0;
  return hip_winograd_f23_conv_f16_last_config(&waves, &fe, &ft, &kind) != -2;
}

float act_alpha(Act act, float alpha) {
  return act == Act::kRelu ? 0.0f : act == Act::kLeaky ? alpha : 1.0f;
}

Verdict run_case(const Problem &p, const Epilogue &e, int waves, bool supported,
                 hipStream_t stream, std::vector<Instance> *ran) {
  const Shape &s = p.s;
  const std::string name = case_shape(s);
  const Instance expected = expected_instance(s, e, waves);
  // Until the launcher reports the instance, the row names the expected one.
  std::string config = case_config(expected, e, p.inputs);
  if (!supported) {
    std::cout << "SKIP shape=" << name << ' ' << config
              << " (no Winograd instances for this GPU)\n";
    return Verdict::kSkip;
  }
  hipdnn_ep_test::timing::CaseScope timing_case(kLeaf, name,
                                                "hip_winograd_f23_conv_f16");
  ResultRow result(name, config);

  std::vector<double> tol;
  const std::vector<double> want = reference(p, e, &tol);

  const size_t in_guard = HIP_WINOGRAD_INPUT_GUARD_BYTES;
  const size_t x_bytes = p.x.size() * sizeof(__half);
  const size_t y_bytes = want.size() * sizeof(__half);
  const size_t store_bytes =
      static_cast<size_t>(hip_winograd_f23_store_bytes(s.k, s.c, 0));
  const size_t bias_bytes = s.k * sizeof(__half);
  DeviceBytes d_x(x_bytes + 2 * in_guard);
  DeviceBytes d_w(p.w.size() * sizeof(__half));
  DeviceBytes d_store(store_bytes + kGuardBytes);
  DeviceBytes d_bias(bias_bytes + kGuardBytes);
  DeviceBytes d_res(y_bytes + kGuardBytes);
  DeviceBytes d_y(y_bytes + 2 * kGuardBytes);
  char *x_ptr = d_x.get() + in_guard;
  char *y_ptr = d_y.get() + kGuardBytes;

  auto upload_x = [&](uint16_t guard) {
    std::vector<uint16_t> host((x_bytes + 2 * in_guard) / 2, guard);
    std::memcpy(host.data() + in_guard / 2, p.x.data(), x_bytes);
    HIP_CHECK(
        hipMemcpy(d_x.get(), host.data(), d_x.size(), hipMemcpyHostToDevice));
  };
  HIP_CHECK(
      hipMemcpy(d_w.get(), p.w.data(), d_w.size(), hipMemcpyHostToDevice));
  // The bias and the residual are followed by NaN: a read past K or past the
  // residual would reach the output.
  {
    std::vector<uint16_t> host(d_bias.size() / 2, kGuardNaN);
    std::memcpy(host.data(), p.bias.data(), bias_bytes);
    HIP_CHECK(hipMemcpy(d_bias.get(), host.data(), d_bias.size(),
                        hipMemcpyHostToDevice));
    host.assign(d_res.size() / 2, kGuardNaN);
    std::memcpy(host.data(), p.residual.data(), y_bytes);
    HIP_CHECK(hipMemcpy(d_res.get(), host.data(), d_res.size(),
                        hipMemcpyHostToDevice));
  }

  // The filter store, as the runtime builds it (real/winograd_conv.cpp). It
  // starts as NaN: the transform must write every half, the zero padding to
  // 16 K and 16 C included, and leave the bytes after it alone.
  HIP_CHECK(hipMemset(d_store.get(), 0xff, store_bytes));
  HIP_CHECK(hipMemset(d_store.get() + store_bytes, kFillByte, kGuardBytes));
  int status = hip_winograd_f23_weight_transform_f16(
      stream, d_w.get(), d_store.get(), s.k, s.c, 0);
  HIP_CHECK(hipStreamSynchronize(stream));
  bool store_ok = status == 0;
  {
    std::vector<unsigned char> bytes(store_bytes + kGuardBytes);
    HIP_CHECK(hipMemcpy(bytes.data(), d_store.get(), bytes.size(),
                        hipMemcpyDeviceToHost));
    // [Kp/16, Cp/16, 12, 16, 16]: the halves past K or C are +0.
    const size_t cblocks = static_cast<size_t>((s.c + 15) / 16);
    for (size_t i = 0; i < store_bytes; i += 2) {
      store_ok = store_ok && !(bytes[i] == 0xff && bytes[i + 1] == 0xff);
      const size_t h = i / 2, block = h / (12 * 256);
      const auto k = static_cast<int64_t>(block / cblocks * 16 + h % 256 / 16);
      const auto c = static_cast<int64_t>(block % cblocks * 16 + h % 16);
      if (k >= s.k || c >= s.c)
        store_ok = store_ok && bytes[i] == 0 && bytes[i + 1] == 0;
    }
    for (size_t i = store_bytes; i < bytes.size(); ++i)
      store_ok = store_ok && bytes[i] == kFillByte;
  }

  const void *bias = e.bias ? d_bias.get() : nullptr;
  const void *residual = e.residual ? d_res.get() : nullptr;
  const float alpha = e.act == Act::kLeaky ? e.alpha : 0.0f;
  const float alpha2 = act_alpha(e.post_act, e.post_alpha);
  auto launch_on = [&](const void *x, const void *store, const void *b,
                       const void *r) {
    return hip_winograd_f23_conv_f16(
        stream, x, store, b, r, y_ptr, s.n, s.c, s.h, s.w, s.k, waves, 1, 0,
        e.act != Act::kNone, alpha, e.scale, alpha2, e.shape_class ? 1 : 0);
  };
  auto launch = [&](uint16_t guard, std::vector<unsigned char> &out) {
    upload_x(guard);
    HIP_CHECK(hipMemset(d_y.get(), kFillByte, d_y.size()));
    const int st = launch_on(x_ptr, d_store.get(), bias, residual);
    HIP_CHECK(hipStreamSynchronize(stream));
    out.resize(d_y.size());
    HIP_CHECK(
        hipMemcpy(out.data(), d_y.get(), out.size(), hipMemcpyDeviceToHost));
    return st;
  };

  std::vector<unsigned char> first, second;
  status = launch(kGuardNaN, first);
  // -2 is a failure too: this library has instances, and the launcher's
  // fallbacks give every case of the suite one.
  if (status != 0) {
    std::cout << "FAIL launch status=" << status << " shape=" << name << ' '
              << config << '\n';
    return Verdict::kFail;
  }
  // The configuration that ran, from the launcher.
  Instance actual{};
  const bool reported = read_instance(&actual);
  if (reported) {
    config = case_config(actual, e, p.inputs);
    result.row.config = config;
    if (ran && std::find(ran->begin(), ran->end(), actual) == ran->end())
      ran->push_back(actual);
  }
  const bool instance_ok = reported && actual == expected;
  // The same case with other guard values: bitwise the same output.
  const bool guard_free = launch(kGuardMax, second) == 0 && first == second;

  bool guards_ok = true;
  for (size_t i = 0; i < kGuardBytes; ++i)
    guards_ok = guards_ok && first[i] == kFillByte &&
                first[kGuardBytes + y_bytes + i] == kFillByte;

  std::vector<__half> got(want.size());
  std::memcpy(got.data(), first.data() + kGuardBytes, y_bytes);
  int64_t bad = 0, first_bad = -1, nonfinite = 0;
  double max_abs = 0.0, err_sq = 0.0, ref_sq = 0.0, max_ratio = 0.0;
  for (size_t i = 0; i < want.size(); ++i) {
    const double g = from_half(got[i]);
    // The reference rounded to half: an overflow of the final rounding is the
    // conv's, not the kernel's.
    const double wh = from_half(to_half(want[i]));
    if (!std::isfinite(wh)) {
      const bool same = std::isnan(wh) ? std::isnan(g) : g == wh;
      if (!same && bad++ == 0)
        first_bad = static_cast<int64_t>(i);
      continue;
    }
    if (!std::isfinite(g)) {
      ++nonfinite;
      if (bad++ == 0)
        first_bad = static_cast<int64_t>(i);
      continue;
    }
    const double d = std::abs(g - want[i]);
    if (!(d <= tol[i]) && bad++ == 0)
      first_bad = static_cast<int64_t>(i);
    max_abs = std::max(max_abs, d);
    max_ratio = std::max(max_ratio, d / tol[i]);
    err_sq += d * d;
    ref_sq += want[i] * want[i];
  }
  const double rel_l2 =
      ref_sq > 0.0 ? std::sqrt(err_sq / ref_sq) : (err_sq > 0.0 ? 1.0 : 0.0);
  // An all-zero reference has no relative error; the per-output tolerance
  // still applies.
  const bool l2_ok = ref_sq == 0.0 || rel_l2 <= kRelL2Limit;
  const bool pass =
      bad == 0 && l2_ok && guards_ok && guard_free && store_ok && instance_ok;

  std::cout << (pass ? "PASS" : "FAIL") << " relL2=" << rel_l2
            << " maxAbs=" << max_abs << " tolUsed=" << max_ratio
            << " shape=" << name << ' ' << config << " bad=" << bad
            << " nonfinite=" << nonfinite
            << " guards=" << (guards_ok ? "ok" : "BAD")
            << " inputGuard=" << (guard_free ? "unused" : "LEAKS")
            << " store=" << (store_ok ? "ok" : "BAD");
  if (!instance_ok)
    std::cout << " instance="
              << (reported ? "UNEXPECTED, want " + instance_name(expected)
                           : std::string("UNREPORTED"));
  if (first_bad >= 0)
    std::cout << " first=" << first_bad << " got=" << from_half(got[first_bad])
              << " want=" << want[first_bad];
  std::cout << '\n';
  result.finish(rel_l2, pass);
  // Timed after the check, so the timed launches never feed the comparison.
  if (pass && s.n * s.k * s.h * s.w * s.c * 9 >= kMinTimedWork) {
    ColdCopies copies({{d_x.get(), d_x.size()},
                       {d_store.get(), store_bytes},
                       {d_bias.get(), bias ? bias_bytes : 0},
                       {d_res.get(), residual ? y_bytes : 0}});
    result.row.time_ms = rotated_mean_ms(stream, copies, [&](int copy) {
      return launch_on(copies.part(copy, 0) + in_guard, copies.part(copy, 1),
                       bias ? copies.part(copy, 2) : nullptr,
                       residual ? copies.part(copy, 3) : nullptr);
    });
  }
  return pass ? Verdict::kPass : Verdict::kFail;
}

// The launcher's argument contract: -1 for a null tensor, a residual outside
// the shape class or off 4-byte alignment; -2 for a configuration that is not
// compiled; -3 for a shape past the 32-bit ranges. The filter transform's
// -3 for a store past them. No kernel runs.
bool run_contract(hipStream_t stream) {
  DeviceBytes d(4096);
  char *p = d.get() + 256;
  auto call = [&](const void *x, const void *bias, const void *res, int64_t h,
                  int waves, int ft, int64_t k = 8) {
    return hip_winograd_f23_conv_f16(stream, x, p, bias, res, p, 1, 4, h, 4, k,
                                     waves, 1, ft, 0, 0.f, 1.f, 1.f, 1);
  };
  int value = 0;
  struct Check {
    const char *what;
    int got, want;
  } checks[] = {
      {"null input", call(nullptr, p, nullptr, 4, 4, 0), -1},
      {"residual without a bias", call(p, nullptr, p, 4, 4, 0), -1},
      {"residual with an odd H", call(p, p, p, 3, 4, 0), -1},
      {"residual off 4-byte alignment", call(p, p, p + 2, 4, 4, 0), -1},
      {"2 waves", call(p, p, nullptr, 4, 2, 0), -2},
      {"raw filter store", call(p, p, nullptr, 4, 8, 1), -2},
      {"input past 2 GiB", call(p, p, nullptr, int64_t(1) << 28, 4, 0), -3},
      {"output past 2^31 halves",
       call(p, p, nullptr, 4, 4, 0, int64_t(1) << 28), -3},
      {"filter store past 2 GiB",
       call(p, p, nullptr, 4, 4, 0, int64_t(1) << 26), -3},
      // C = 4 pads to 16: K = 5592401 pads to 5592416, a store of 2 GiB + 4 KiB
      // that fits unpadded; one K less fits padded. 2 waves is not compiled,
      // so a store the range check lets through returns -2 and runs nothing.
      {"padded filter store past 2 GiB",
       call(p, p, nullptr, 4, 2, 0, 5592401), -3},
      {"padded filter store just under 2 GiB",
       call(p, p, nullptr, 4, 2, 0, 5592400), -2},
      {"weight transform store past 2 GiB",
       hip_winograd_f23_weight_transform_f16(stream, p, p, int64_t(1) << 14,
                                             int64_t(1) << 14, 0),
       -3},
      {"weight transform K past 2^23",
       hip_winograd_f23_weight_transform_f16(stream, p, p, int64_t(1) << 62,
                                             16, 0),
       -3},
      {"last_config with a null argument",
       hip_winograd_f23_conv_f16_last_config(&value, &value, &value, nullptr),
       -1},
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
  std::vector<Instance> ran; // the instances the launcher reported
  void add(Verdict v) {
    (v == Verdict::kPass ? pass : v == Verdict::kFail ? fail : skip)++;
  }
};

// Every epilogue the shape admits (a residual needs the shape class) with 4
// and 8 waves.
void run_shape(const Shape &s, uint64_t seed, bool supported,
               hipStream_t stream, Tally *tally) {
  const Problem p = make_problem(s, Inputs::kRandom, seed);
  for (const Epilogue &e : kEpilogues) {
    if (e.residual && !shape_class(s, true))
      continue;
    for (int waves : {4, 8})
      tally->add(run_case(p, e, waves, supported, stream, &tally->ran));
  }
}

// Every compiled instance ran at least once (as the launcher reports).
bool run_instance_coverage(const Tally &tally) {
  bool ok = true;
  for (const Instance &in : kCompiled) {
    const bool ran =
        std::find(tally.ran.begin(), tally.ran.end(), in) != tally.ran.end();
    std::cout << (ran ? "PASS" : "FAIL") << " instance " << instance_name(in)
              << (ran ? " ran" : " did not run") << '\n';
    ok = ok && ran;
  }
  return ok;
}

// Value-range and non-finite cases, at every tier.
void run_special(bool supported, hipStream_t stream, Tally *tally) {
  const Epilogue plain = {false, Act::kNone, 0.f, false,
                          1.f,   Act::kNone, 0.f, true};
  const Epilogue with_bias = {true, Act::kNone, 0.f, false,
                              1.f,  Act::kNone, 0.f, true};
  const Epilogue relu_general = {true, Act::kRelu, 0.f, false,
                                 1.f,  Act::kNone, 0.f, false};
  const Epilogue relu_class = {true, Act::kRelu, 0.f, false,
                               1.f,  Act::kNone, 0.f, true};
  const Epilogue relu_res = {true, Act::kRelu, 0.f, true,
                             1.f,  Act::kNone, 0.f, true};
  const Epilogue relu_res_post = {true, Act::kRelu, 0.f, true,
                                  0.5f, Act::kRelu, 0.f, true};
  // The largest inputs of the kernel's value range: the fp16 input transform
  // sums up to four inputs, so it is finite for |x| <= 65504 / 4 (the design
  // note docs/design/winograd-conv.md, "Value range"; larger inputs are a
  // known limit, recorded in test/numeric/tests/test_conv_winograd.py).
  for (const Shape &s : {Shape{1, 16, 6, 6, 16, 1}, Shape{1, 3, 7, 9, 8, 1}}) {
    const Problem outer = make_problem(s, Inputs::kOuterLarge, 11);
    const Problem large = make_problem(s, Inputs::kLargeInput, 12);
    for (int waves : {4, 8})
      for (const Epilogue &e : {plain, with_bias}) {
        tally->add(run_case(outer, e, waves, supported, stream, &tally->ran));
        tally->add(run_case(large, e, waves, supported, stream, &tally->ran));
      }
  }
  // Relu(conv + bias) with a -inf bias is 0, in every epilogue.
  for (const Shape &s :
       {Shape{1, 16, 6, 6, 16, 1}, Shape{1, 24, 8, 8, 24, 1}}) {
    const Problem p = make_problem(s, Inputs::kNegInfBias, 13);
    for (int waves : {4, 8})
      for (const Epilogue &e :
           {relu_general, relu_class, relu_res, relu_res_post})
        tally->add(run_case(p, e, waves, supported, stream, &tally->ran));
  }
}

struct Options {
  int coverage = 3;
  // One explicit case (make test_custom): --n --c --h --w --k.
  bool custom = false;
  Shape shape = {0, 0, 0, 0, 0, 1};
  Epilogue epilogue = {true, Act::kNone, 0.1f, false,
                       1.f,  Act::kNone, 0.1f, true};
  int waves = 0; // 0: the compiler's rule
};

void usage(const char *exe) {
  std::cerr << "usage: " << exe << " [--coverage 1|2|3]\n"
            << "       " << exe
            << " --n N --c C --h H --w W --k K [--bias 0|1]"
               " [--act none|relu|leaky] [--alpha A] [--residual 0|1]"
               " [--scale S] [--post-act none|relu|leaky] [--post-alpha A]"
               " [--waves 0|4|8] [--shape-class 0|1]\n";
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
  int64_t *dims[] = {&o->shape.n, &o->shape.c, &o->shape.h, &o->shape.w,
                     &o->shape.k};
  const char *dim_flags[] = {"--n", "--c", "--h", "--w", "--k"};
  bool have_dim[5] = {false, false, false, false, false};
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
    for (int d = 0; d < 5; ++d)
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
    } else if (argument == "--waves") {
      ok = value == "0" || value == "4" || value == "8";
      o->waves = std::atoi(value.c_str());
    } else if (argument == "--shape-class") {
      ok = parse_bool(value, &e.shape_class);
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
  if (!(have_dim[0] && have_dim[1] && have_dim[2] && have_dim[3] &&
        have_dim[4] && s.n >= 1 && s.c >= 1 && s.h >= 1 && s.w >= 1 &&
        s.k >= 1))
    return false;
  // The launcher's 32-bit ranges (it returns -3 past them).
  constexpr int64_t kMax = INT64_C(0x7fffffff);
  if (s.n * s.c * s.h * s.w * 2 + 2 * HIP_WINOGRAD_INPUT_GUARD_BYTES > kMax ||
      s.n * s.k * s.h * s.w > kMax ||
      hip_winograd_f23_store_bytes(s.k, s.c, 0) > kMax)
    return false;
  // The residual instances are shape-class kernels.
  return !e.residual || shape_class(s, e.bias);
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
  const bool device = device_supported(&arch);
  const bool supported = device && library_has_instances();
  std::cout << "winograd_conv fp16 coverage=" << coverage << " device=" << arch
            << (supported ? ""
                : device  ? " (kernels built without Winograd instances: every"
                            " case is skipped)"
                          : " (unsupported: every case is skipped)")
            << '\n';
  hipdnn_ep_test::timing::printTimingMode();

  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  Tally tally;
  if (options.custom) {
    const int waves = options.waves ? options.waves : rule_waves(options.shape);
    const Problem p = make_problem(options.shape, Inputs::kRandom, 1);
    tally.add(run_case(p, options.epilogue, waves, supported, stream, nullptr));
  } else {
    int shapes = 0;
    for (const Shape &shape : kShapes)
      shapes += shape.min_coverage <= coverage;
    std::cout << "coverage=" << coverage << " -> running " << shapes
              << " typical shape(s) x "
              << sizeof(kEpilogues) / sizeof(kEpilogues[0])
              << " epilogue(s) x 2 wave configurations (a residual epilogue"
                 " only on a shape of the class), plus the value-range,"
                 " -inf bias, contract and instance-coverage cases\n";
    uint64_t seed = 0;
    for (const Shape &shape : kShapes) {
      ++seed;
      if (shape.min_coverage > coverage)
        continue;
      run_shape(shape, seed, supported, stream, &tally);
    }
    run_special(supported, stream, &tally);
    if (supported) {
      const bool contract = run_contract(stream);
      tally.add(contract ? Verdict::kPass : Verdict::kFail);
      const bool instances = run_instance_coverage(tally);
      tally.add(instances ? Verdict::kPass : Verdict::kFail);
    }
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
