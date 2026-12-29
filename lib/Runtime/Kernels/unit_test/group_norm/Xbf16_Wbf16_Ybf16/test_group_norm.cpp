/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Standalone unit test for com.microsoft GroupNorm (hip_group_norm) with
 * bf16 input, scale, bias and output, both layouts, with and without SiLU,
 * against a CPU fp64 reference computed from the rounded inputs.
 *
 * Every shape also runs without a workspace (the fused path) and with a
 * workspace too small for the planned split (a shrunk split), with misaligned
 * tensors (scalar access), and twice with the same workspace to check that
 * the output is bitwise deterministic.
 *
 * The epilogue of hip_group_norm_ex (a residual, ReLU, LeakyReLU) runs on
 * every shape and every one of those paths. Its output is also compared
 * element for element with the Add and activation applied on the host to
 * what the op stores without the epilogue, which is what the epilogue stands
 * for.
 *
 * Every case that passes is timed with the shared UT timer on rotated copies
 * of its inputs. --n --c --spatial --groups (with optional --layout, --silu,
 * --activation, --residual, --alpha and --workspace) run one given case
 * through the same check and timer.
 */

#include "hip_custom_kernels.h"

#include "../../common/hip_adaptive_timing.h"

#include <hip/hip_bf16.h>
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

// The one dtype of this leaf: input, scale, bias and output.
using Elem = __hip_bfloat16;
constexpr const char *kLeaf = "group_norm/Xbf16_Wbf16_Ybf16";

constexpr int kGuardElements = 32;
// A shape this small takes a few microseconds per call. On some HIP runtimes
// the event timer then returns non-positive elapsed times, and the shared
// timer rejects the case. Smaller shapes are checked for correctness only.
constexpr int64_t kMinTimedElements = int64_t(1) << 20;
constexpr unsigned char kFillByte = 0x7f;

struct Shape {
  int64_t n;
  int64_t c;
  int64_t spatial;
  int64_t groups;
  int min_coverage;
};

constexpr Shape kShapes[] = {
    {1, 64, 16, 32, 1},        // tiny: fused path
    {2, 40, 1000, 8, 1},       // odd channels per group (5)
    {1, 320, 4096, 32, 1},     // channels per group 10
    {2, 128, 997, 1, 1},       // G = 1, prime spatial
    {1, 256, 257, 256, 1},     // G = C
    {1, 64, 1, 32, 1},         // spatial = 1
    {3, 96, 4096, 32, 2},      // N = 3
    {1, 4096, 64, 1, 2},       // a group wider than one block
    {2, 3000, 40, 1, 2},       // uneven slices of one group
    {1, 512, 9216, 32, 2},     // VAE 96x96
    {1, 512, 36864, 32, 3},    // VAE 192x192
    {1, 256, 147456, 32, 3},   // VAE 384x384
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

template <typename T> struct TypeInfo;

template <> struct TypeInfo<__half> {
  static constexpr int kDtype = HIP_DTYPE_FLOAT16;
  static constexpr const char *kName = "fp16";
  static constexpr double kAtol = 4e-3, kRtol = 4e-3;
  static constexpr double kLargeOffset = 256.0;
  static constexpr double kWideRange = 3e4;
  static constexpr double kComputeEps = 0x1.0p-24;
  static __half from(double v) { return __float2half(static_cast<float>(v)); }
  static double to(__half v) { return __half2float(v); }
  using Compute = float;
  static Compute load(__half v) { return __half2float(v); }
  static __half store(Compute v) { return __float2half(v); }
  // The device has an fp32 fma that writes an fp16 result, rounded once from
  // the exact value. Where the op stores the fp32 result instead, that is
  // rounded a second time: one result in about 2^14 is then the other fp16
  // neighbour. An epilogue that rounds the norm may use either.
  static constexpr bool kNormRoundsOnce = true;
};

template <> struct TypeInfo<__hip_bfloat16> {
  static constexpr int kDtype = HIP_DTYPE_BFLOAT16;
  static constexpr const char *kName = "bf16";
  static constexpr double kAtol = 3e-2, kRtol = 2e-2;
  static constexpr double kLargeOffset = 32.0;
  static constexpr double kWideRange = 1e15;
  static constexpr double kComputeEps = 0x1.0p-24;
  static __hip_bfloat16 from(double v) {
    return __float2bfloat16(static_cast<float>(v));
  }
  static double to(__hip_bfloat16 v) { return __bfloat162float(v); }
  using Compute = float;
  static Compute load(__hip_bfloat16 v) { return __bfloat162float(v); }
  static __hip_bfloat16 store(Compute v) { return __float2bfloat16(v); }
  static constexpr bool kNormRoundsOnce = false;
};

template <> struct TypeInfo<float> {
  static constexpr int kDtype = HIP_DTYPE_FLOAT32;
  static constexpr const char *kName = "fp32";
  static constexpr double kAtol = 1e-4, kRtol = 1e-4;
  static constexpr double kLargeOffset = 1e4;
  static constexpr double kWideRange = 1e15;
  static constexpr double kComputeEps = 0x1.0p-24;
  static float from(double v) { return static_cast<float>(v); }
  static double to(float v) { return v; }
  using Compute = float;
  static Compute load(float v) { return v; }
  static float store(Compute v) { return v; }
  static constexpr bool kNormRoundsOnce = false;
};

template <> struct TypeInfo<double> {
  static constexpr int kDtype = HIP_DTYPE_FLOAT64;
  static constexpr const char *kName = "fp64";
  static constexpr double kAtol = 1e-9, kRtol = 1e-9;
  static constexpr double kLargeOffset = 1e8;
  static constexpr double kWideRange = 1e100;
  static constexpr double kComputeEps = 0x1.0p-53;
  static double from(double v) { return v; }
  static double to(double v) { return v; }
  using Compute = double;
  static Compute load(double v) { return v; }
  static double store(Compute v) { return v; }
  static constexpr bool kNormRoundsOnce = false;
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

// Mean milliseconds of the complete op `entry`; launch(c) reads operand
// copy c.
template <class Launch>
double rotated_mean_ms(hipStream_t stream, const ColdCopies &copies,
                       const char *entry, Launch &&launch) {
  return hipdnn_ep_test::timing::adaptiveRotatedMeanMs(
      stream, copies, launch, hold_release_flag(),
      [&](const int *flag) { hold_stream_kernel<<<1, 1, 0, stream>>>(flag); },
      warm_timing(), kColdSettleBytes, "group_norm", entry);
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
      std::fprintf(f_, "op,leaf,arch,mode,shape,config,time_ms,relL2,verdict\n");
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
                 env_or("HIPDNN_RESULTS_OP", "group_norm"),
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

// kLargeOffset puts |mean| / stddev near the dtype's precision limit (each
// value keeps a few bits below the unit spread); E[x^2] - mean^2 fails there.
// kOutliers adds sparse +-32 spikes on top, so some threads start their
// accumulation far from the group mean.
// kWideRange spans most of the dtype's range (squared deviations still fit
// the fp32 accumulator for fp16), to catch intermediate overflow.
// kConstantGroup makes group 0 one repeated large value: the output must be
// exactly beta, which folding the mean into the bias does not give.
// kNonFinite puts a NaN inside group 0 and +Inf at the first element of
// group 1: those groups must be NaN and every other group unaffected.
// kNegativeZero is kConstantGroup with a negative scale and a -0 bias in
// group 0, whose norm is then -0: the op must store -0, which only a Relu
// turns into +0.
enum class Inputs {
  kSmallOffset,
  kLargeOffset,
  kOutliers,
  kWideRange,
  kConstantGroup,
  kNonFinite,
  kNegativeZero
};

const char *inputs_name(Inputs inputs) {
  switch (inputs) {
  case Inputs::kSmallOffset:
    return "offset";
  case Inputs::kLargeOffset:
    return "large";
  case Inputs::kOutliers:
    return "outliers";
  case Inputs::kWideRange:
    return "wide";
  case Inputs::kConstantGroup:
    return "constant";
  case Inputs::kNonFinite:
    return "nonfinite";
  case Inputs::kNegativeZero:
    return "negzero";
  }
  return "?";
}

enum class WorkspaceMode { kFull, kNone, kSmall, kMisaligned };

const char *mode_name(WorkspaceMode mode) {
  switch (mode) {
  case WorkspaceMode::kFull:
    return "split";
  case WorkspaceMode::kNone:
    return "no-workspace";
  case WorkspaceMode::kSmall:
    return "small-workspace";
  default:
    return "misaligned";
  }
}

// The residual of hip_group_norm_ex. kCancel is the negated output of the op
// without the epilogue (-0 where that is zero), so the sum is zero only if
// the op adds the residual to the norm it would have stored: the bits of the
// norm that the element type cannot hold must not survive the Add.
enum class Residual { kNone, kRandom, kCancel };

struct Epilogue {
  int activation = HIP_GROUP_NORM_ACT_NONE;
  Residual residual = Residual::kNone;
  float alpha = 0.0f;
  // hip_group_norm takes neither a residual nor these activations.
  bool extended() const {
    return residual != Residual::kNone ||
           activation > HIP_GROUP_NORM_ACT_SILU;
  }
};

constexpr float kLeakySlope = 0.2f;

const char *activation_name(int activation) {
  switch (activation) {
  case HIP_GROUP_NORM_ACT_SILU:
    return "silu";
  case HIP_GROUP_NORM_ACT_RELU:
    return "relu";
  case HIP_GROUP_NORM_ACT_LEAKY_RELU:
    return "leaky";
  default:
    return "none";
  }
}

const char *residual_name(Residual residual) {
  switch (residual) {
  case Residual::kRandom:
    return "residual";
  case Residual::kCancel:
    return "cancel";
  default:
    return "no-residual";
  }
}

// The epilogue in fp64, for the reference.
double apply_epilogue(double v, int activation, float alpha) {
  switch (activation) {
  case HIP_GROUP_NORM_ACT_SILU:
    return v / (1.0 + std::exp(-v));
  case HIP_GROUP_NORM_ACT_RELU:
    return v > 0.0 ? v : 0.0;
  case HIP_GROUP_NORM_ACT_LEAKY_RELU:
    return v < 0.0 ? static_cast<double>(alpha) * v : v;
  default:
    return v;
  }
}

// What a separate Add and Relu / LeakyRelu store, given the tensor `norm`
// that the op stores without the epilogue. Each op reads a stored tensor and
// computes in the kernel's compute type; Relu is max(y, +0), which gives +0
// for a NaN or -0 sum.
template <typename T>
T separate_ops(T norm, const T *residual, const Epilogue &ep) {
  using Info = TypeInfo<T>;
  using A = typename Info::Compute;
  A y = Info::load(norm);
  if (residual)
    y = Info::load(Info::store(y + Info::load(*residual)));
  if (ep.activation == HIP_GROUP_NORM_ACT_RELU)
    y = y > A(0) ? y : A(0);
  else if (ep.activation == HIP_GROUP_NORM_ACT_LEAKY_RELU)
    y = y < A(0) ? A(ep.alpha) * y : y;
  return Info::store(y);
}

// The same bits, so the sign of a zero counts. Any NaN equals any NaN.
template <typename T> bool same_element(T got, T want) {
  using Info = TypeInfo<T>;
  const auto g = Info::load(got), w = Info::load(want);
  if (std::isnan(g) || std::isnan(w))
    return std::isnan(g) && std::isnan(w);
  return std::memcmp(&got, &want, sizeof(T)) == 0;
}

// The 16-bit float next to `v`, above or below it.
template <typename T> T neighbour(T v, bool above) {
  static_assert(sizeof(T) == sizeof(uint16_t), "a 16-bit float");
  uint16_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  const bool negative = (bits & 0x8000) != 0;
  const uint16_t magnitude = bits & 0x7fff;
  if (magnitude == 0)
    bits = (above ? 0 : 0x8000) | 1;
  else
    bits = (bits & 0x8000) | (negative == above ? magnitude - 1 : magnitude + 1);
  std::memcpy(&v, &bits, sizeof(bits));
  return v;
}

// Elements of a case that may differ from the separate ops by one step of
// the norm (TypeInfo::kNormRoundsOnce): eight times the expected 2^-14 of
// them, and a few for a small tensor.
constexpr int64_t kOneStepShare = 2048;
constexpr int64_t kOneStepFew = 4;

int64_t offset_of(const Shape &s, int channels_last, int64_t n, int64_t c,
                  int64_t p) {
  return channels_last ? (n * s.spatial + p) * s.c + c
                       : (n * s.c + c) * s.spatial + p;
}

// Reference from the values the kernel actually reads, accumulated in long
// double relative to the group's first value so it stays exact for fp64
// inputs with a large offset. *conditioning receives |mean| * |gamma| / std
// per element: rounding the mean costs about eps times that in the output. A
// group without spread has an exactly representable mean, so its
// conditioning is 0. NaN and Inf propagate as in the exact formula. The
// result is the norm before the epilogue.
std::vector<double> reference(const Shape &s, int channels_last,
                              double epsilon, const std::vector<double> &x,
                              const std::vector<double> &gamma,
                              const std::vector<double> &beta,
                              std::vector<double> *conditioning) {
  using LD = long double;
  std::vector<double> y(x.size());
  conditioning->assign(x.size(), 0.0);
  const int64_t cpg = s.c / s.groups;
  const LD count = static_cast<LD>(cpg * s.spatial);
  for (int64_t n = 0; n < s.n; ++n) {
    for (int64_t g = 0; g < s.groups; ++g) {
      const LD shift = x[offset_of(s, channels_last, n, g * cpg, 0)];
      LD sum = 0.0L;
      for (int64_t c = g * cpg; c < (g + 1) * cpg; ++c)
        for (int64_t p = 0; p < s.spatial; ++p)
          sum += x[offset_of(s, channels_last, n, c, p)] - shift;
      const LD mean = shift + sum / count;
      LD sq = 0.0L;
      for (int64_t c = g * cpg; c < (g + 1) * cpg; ++c)
        for (int64_t p = 0; p < s.spatial; ++p) {
          const LD d = x[offset_of(s, channels_last, n, c, p)] - mean;
          sq += d * d;
        }
      const LD inv = 1.0L / std::sqrt(sq / count + epsilon);
      const LD cond = sq == 0.0L ? 0.0L : std::abs(mean) * inv;
      for (int64_t c = g * cpg; c < (g + 1) * cpg; ++c)
        for (int64_t p = 0; p < s.spatial; ++p) {
          const int64_t o = offset_of(s, channels_last, n, c, p);
          y[o] = static_cast<double>((x[o] - mean) * inv * gamma[c]) +
                 beta[c];
          (*conditioning)[o] = static_cast<double>(cond * std::abs(gamma[c]));
        }
    }
  }
  return y;
}

std::string case_shape(const Shape &s) {
  char buffer[96];
  std::snprintf(buffer, sizeof(buffer), "N%lld_C%lld_HW%lld_G%lld",
                static_cast<long long>(s.n), static_cast<long long>(s.c),
                static_cast<long long>(s.spatial),
                static_cast<long long>(s.groups));
  return buffer;
}

template <typename T>
bool run_case(const Shape &s, uint64_t seed, int channels_last,
              WorkspaceMode mode, Inputs inputs, const Epilogue &ep,
              hipStream_t stream) {
  using Info = TypeInfo<T>;
  using A = typename Info::Compute;
  const float epsilon = 1e-5f;
  const bool extended = ep.extended();
  const bool has_residual = ep.residual != Residual::kNone;
  const char *entry = extended ? "hip_group_norm_ex" : "hip_group_norm";
  // The op has no tuned configurations: every row names the fixed path, and
  // an `ex` row the epilogue hip_group_norm_ex ran.
  char config[160];
  if (extended)
    std::snprintf(config, sizeof(config), "fixed:%s:%s:%s:%s:ex:%s:%s",
                  Info::kName, channels_last ? "nhwc" : "nchw",
                  mode_name(mode), inputs_name(inputs),
                  activation_name(ep.activation), residual_name(ep.residual));
  else
    std::snprintf(config, sizeof(config), "fixed:%s:%s:%s:%s:silu%d",
                  Info::kName, channels_last ? "nhwc" : "nchw",
                  mode_name(mode), inputs_name(inputs), ep.activation);
  const std::string name = case_shape(s);
  hipdnn_ep_test::timing::CaseScope timing_case(kLeaf, name, entry);
  ResultRow result(name, config);

  const int64_t elements = s.n * s.c * s.spatial;
  Rng rng(seed);
  std::vector<T> hx(elements), hgamma(s.c), hbeta(s.c);
  std::vector<double> x(elements), gamma(s.c), beta(s.c);
  const int64_t cpg = s.c / s.groups;
  for (int64_t n = 0; n < s.n; ++n)
    for (int64_t c = 0; c < s.c; ++c) {
      const double group_shift = ((c / cpg) % 3) + 0.5 * n;
      const bool large = inputs == Inputs::kLargeOffset ||
                         inputs == Inputs::kOutliers;
      const double shift = large
                               ? Info::kLargeOffset * (1.0 + 0.1 * group_shift)
                               : 4.0 * group_shift - 2.0;
      for (int64_t p = 0; p < s.spatial; ++p) {
        const int64_t o = offset_of(s, channels_last, n, c, p);
        double v = shift + rng.uniform();
        if (inputs == Inputs::kOutliers && (c * s.spatial + p) % 61 == 0)
          v += (p & 1) ? 32.0 : -32.0;
        if (inputs == Inputs::kWideRange)
          v = Info::kWideRange * rng.uniform();
        if ((inputs == Inputs::kConstantGroup ||
             inputs == Inputs::kNegativeZero) &&
            c < cpg)
          v = Info::kLargeOffset * (1.0 + 0.5 * n);
        hx[o] = Info::from(v);
        x[o] = Info::to(hx[o]);
      }
    }
  if (inputs == Inputs::kNonFinite) {
    for (int64_t n = 0; n < s.n; ++n) {
      const int64_t nan_at =
          s.spatial > 1 ? offset_of(s, channels_last, n, 0, s.spatial / 2)
                        : offset_of(s, channels_last, n, cpg - 1, 0);
      hx[nan_at] = Info::from(std::numeric_limits<double>::quiet_NaN());
      x[nan_at] = Info::to(hx[nan_at]);
      if (s.groups > 1) {
        const int64_t inf_at = offset_of(s, channels_last, n, cpg, 0);
        hx[inf_at] = Info::from(std::numeric_limits<double>::infinity());
        x[inf_at] = Info::to(hx[inf_at]);
      }
    }
  }
  for (int64_t c = 0; c < s.c; ++c) {
    hgamma[c] = Info::from(1.0 + 0.5 * rng.uniform());
    hbeta[c] = Info::from(0.25 * rng.uniform());
    if (inputs == Inputs::kNegativeZero && c < cpg) {
      hgamma[c] = Info::store(-Info::load(hgamma[c]));
      hbeta[c] = Info::store(-A(0));
    }
    gamma[c] = Info::to(hgamma[c]);
    beta[c] = Info::to(hbeta[c]);
  }
  std::vector<double> conditioning;
  const std::vector<double> norm =
      reference(s, channels_last, epsilon, x, gamma, beta, &conditioning);

  // Misaligned tensors start one element past a 256-byte boundary.
  const size_t skew = mode == WorkspaceMode::kMisaligned ? sizeof(T) : 0;
  const size_t data_bytes = elements * sizeof(T);
  const size_t guard_bytes = kGuardElements * sizeof(T);
  DeviceBytes d_x(data_bytes + skew);
  DeviceBytes d_gamma(s.c * sizeof(T));
  DeviceBytes d_beta(s.c * sizeof(T));
  DeviceBytes d_y(data_bytes + 2 * guard_bytes + skew);
  DeviceBytes d_residual(has_residual ? data_bytes + skew : 0);
  T *x_ptr = reinterpret_cast<T *>(d_x.get() + skew);
  T *y_ptr = reinterpret_cast<T *>(d_y.get() + guard_bytes + skew);
  T *residual_ptr =
      has_residual ? reinterpret_cast<T *>(d_residual.get() + skew) : nullptr;
  HIP_CHECK(hipMemcpy(x_ptr, hx.data(), data_bytes, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_gamma.get(), hgamma.data(), s.c * sizeof(T),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_beta.get(), hbeta.data(), s.c * sizeof(T),
                      hipMemcpyHostToDevice));

  size_t ws_bytes = hip_group_norm_workspace_bytes(
      s.n, s.c, s.spatial, s.groups, channels_last, Info::kDtype);
  if (mode == WorkspaceMode::kNone)
    ws_bytes = 0;
  else if (mode == WorkspaceMode::kSmall)
    ws_bytes /= 7;
  DeviceBytes d_ws(ws_bytes);

  // The op with epilogue `e` over the given operands, through the entry
  // point that takes it.
  auto run_op = [&](const void *xp, const void *gp, const void *bp,
                    const void *rp, const Epilogue &e) {
    void *ws = ws_bytes ? d_ws.get() : nullptr;
    if (!e.extended())
      return hip_group_norm(stream, xp, gp, bp, y_ptr, s.n, s.c, s.spatial,
                            s.groups, channels_last, e.activation, epsilon,
                            ws, ws_bytes, Info::kDtype);
    return hip_group_norm_ex(stream, xp, gp, bp, rp, y_ptr, s.n, s.c,
                             s.spatial, s.groups, channels_last, e.activation,
                             e.alpha, epsilon, ws, ws_bytes, Info::kDtype);
  };
  auto launch = [&](const Epilogue &e) {
    HIP_CHECK(hipMemset(d_y.get(), kFillByte, d_y.size()));
    return run_op(x_ptr, d_gamma.get(), d_beta.get(),
                  e.residual != Residual::kNone ? residual_ptr : nullptr, e);
  };
  auto download = [&](std::vector<unsigned char> &out) {
    HIP_CHECK(hipStreamSynchronize(stream));
    out.resize(d_y.size());
    HIP_CHECK(hipMemcpy(out.data(), d_y.get(), out.size(),
                        hipMemcpyDeviceToHost));
  };

  // What the op stores without the epilogue: the operand of the separate
  // ops, and of the cancelling residual. SiLU is not compared with separate
  // ops (the device's exp is not the host's).
  const bool check_separate =
      extended && ep.activation != HIP_GROUP_NORM_ACT_SILU;
  std::vector<T> stored_norm;
  if (check_separate || ep.residual == Residual::kCancel) {
    const int norm_status = launch(Epilogue{});
    if (norm_status != static_cast<int>(hipSuccess)) {
      std::cout << "FAIL launch status=" << norm_status << " shape=" << name
                << ' ' << config << " (without the epilogue)\n";
      return false;
    }
    std::vector<unsigned char> bytes;
    download(bytes);
    stored_norm.resize(elements);
    std::memcpy(stored_norm.data(), bytes.data() + skew + guard_bytes,
                data_bytes);
  }
  std::vector<T> hresidual;
  if (has_residual) {
    hresidual.resize(elements);
    Rng residual_rng(seed ^ 0x7e51d0a1ull);
    for (int64_t i = 0; i < elements; ++i) {
      if (ep.residual == Residual::kCancel) {
        const A v = Info::load(stored_norm[i]);
        hresidual[i] = Info::store(v == A(0) ? -A(0) : -v);
      } else {
        hresidual[i] = Info::from(2.0 * residual_rng.uniform());
      }
    }
    HIP_CHECK(hipMemcpy(residual_ptr, hresidual.data(), data_bytes,
                        hipMemcpyHostToDevice));
  }

  int status = launch(ep);
  if (status != static_cast<int>(hipSuccess)) {
    std::cout << "FAIL launch status=" << status << " shape=" << name << ' '
              << config << '\n';
    return false;
  }
  std::vector<unsigned char> first;
  download(first);

  bool deterministic = true;
  if (mode == WorkspaceMode::kFull) {
    std::vector<unsigned char> second;
    if (launch(ep) != static_cast<int>(hipSuccess))
      return false;
    download(second);
    deterministic = first == second;
  }

  bool guards_ok = true;
  const size_t tail = skew + guard_bytes + data_bytes;
  for (size_t i = 0; i < guard_bytes; ++i)
    guards_ok = guards_ok && first[skew + i] == kFillByte &&
                first[tail + i] == kFillByte;

  std::vector<T> got(elements);
  std::memcpy(got.data(), first.data() + skew + guard_bytes, data_bytes);
  int64_t bad = 0, first_bad = -1;
  double max_abs = 0.0, err_sq = 0.0, ref_sq = 0.0, first_want = 0.0;
  // A LeakyReLU slope above 1 scales the error of its operand.
  const double slack = ep.activation == HIP_GROUP_NORM_ACT_LEAKY_RELU
                           ? std::max(1.0, std::abs(double(ep.alpha)))
                           : 1.0;
  for (int64_t i = 0; i < elements; ++i) {
    const double g = Info::to(got[i]);
    const double r = has_residual ? Info::to(hresidual[i]) : 0.0;
    // Without a residual nothing is added: -0 + 0 would be +0.
    const double want = apply_epilogue(has_residual ? norm[i] + r : norm[i],
                                       ep.activation, ep.alpha);
    // A group that is not finite has no tolerance: its NaN stays NaN, or
    // Relu makes it 0.
    if (std::isnan(norm[i]) || std::isnan(want)) {
      const bool same = std::isnan(want) ? std::isnan(g) : g == want;
      if (!same && bad++ == 0) {
        first_bad = i;
        first_want = want;
      }
      continue;
    }
    // A zero has the reference's sign: a reciprocal of the output reads it.
    if (g == 0.0 && want == 0.0 && std::signbit(g) != std::signbit(want)) {
      if (bad++ == 0) {
        first_bad = i;
        first_want = want;
      }
      continue;
    }
    const double d = std::isfinite(g) ? std::abs(g - want)
                                      : std::numeric_limits<double>::infinity();
    // Even an exact algorithm rounds the mean to the compute type; allow a
    // few ulps of it on top of the dtype tolerance. A residual can cancel the
    // norm, whose error stays that of its own magnitude.
    const double scale =
        has_residual ? std::abs(norm[i]) + std::abs(r) : std::abs(want);
    const double tol = slack * (Info::kAtol + Info::kRtol * scale +
                                16.0 * Info::kComputeEps * conditioning[i]);
    if (!(d <= tol)) {
      if (bad++ == 0) {
        first_bad = i;
        first_want = want;
      }
    }
    max_abs = std::max(max_abs, d);
    err_sq += d * d;
    ref_sq += want * want;
  }
  const double rel_l2 = std::sqrt(err_sq / std::max(ref_sq, 1e-30));

  int64_t unequal = 0, first_unequal = -1, one_step = 0;
  if (check_separate)
    for (int64_t i = 0; i < elements; ++i) {
      const T *r = has_residual ? &hresidual[i] : nullptr;
      if (same_element(got[i], separate_ops<T>(stored_norm[i], r, ep)))
        continue;
      if constexpr (Info::kNormRoundsOnce) {
        bool next = false;
        for (bool above : {true, false})
          next = next ||
                 same_element(got[i],
                              separate_ops<T>(neighbour(stored_norm[i], above),
                                              r, ep));
        if (next) {
          ++one_step;
          continue;
        }
      }
      if (unequal++ == 0)
        first_unequal = i;
    }
  const bool separate_ok =
      unequal == 0 && one_step <= kOneStepFew + elements / kOneStepShare;
  const bool pass =
      status == 0 && bad == 0 && separate_ok && guards_ok && deterministic;

  std::cout << (pass ? "PASS" : "FAIL") << " relL2=" << rel_l2
            << " maxAbs=" << max_abs << " shape=" << name << ' ' << config
            << " bad=" << bad << " guards=" << (guards_ok ? "ok" : "BAD")
            << " deterministic=" << (deterministic ? "yes" : "NO");
  if (check_separate)
    std::cout << " separate-ops=" << (separate_ok ? "equal" : "DIFFER")
              << " one-step=" << one_step;
  if (first_bad >= 0)
    std::cout << " first=" << first_bad << " got=" << Info::to(got[first_bad])
              << " want=" << first_want;
  if (first_unequal >= 0)
    std::cout << " unequal=" << unequal << " at=" << first_unequal
              << " got=" << Info::to(got[first_unequal]) << " separate="
              << Info::to(separate_ops<T>(
                     stored_norm[first_unequal],
                     has_residual ? &hresidual[first_unequal] : nullptr, ep));
  std::cout << '\n';
  result.finish(rel_l2, pass);
  // Timed after the check, so the timed launches never feed the comparison.
  // The copies keep the skew of a misaligned case.
  if (pass && s.n * s.c * s.spatial >= kMinTimedElements) {
    ColdCopies copies({{d_x.get(), data_bytes + skew},
                       {d_gamma.get(), s.c * sizeof(T)},
                       {d_beta.get(), s.c * sizeof(T)},
                       {d_residual.get(), d_residual.size()}});
    result.row.time_ms = rotated_mean_ms(stream, copies, entry, [&](int copy) {
      return run_op(copies.part(copy, 0) + skew, copies.part(copy, 1),
                    copies.part(copy, 2),
                    has_residual ? copies.part(copy, 3) + skew : nullptr, ep);
    });
  }
  return pass;
}

// The hip_group_norm_ex cases of every shape and layout. A half type takes
// its own kernels (the norm is rounded where the separate ops store it) for
// a LeakyReLU and for a residual that is not followed by SiLU; every other
// epilogue runs in the kernels of the plain norm. `every_shape` cases also
// run on the shapes that skip the fallbacks.
struct EpilogueCase {
  WorkspaceMode mode;
  Inputs inputs;
  Epilogue epilogue;
  bool every_shape;
};

constexpr int kRelu = HIP_GROUP_NORM_ACT_RELU;
constexpr int kLeaky = HIP_GROUP_NORM_ACT_LEAKY_RELU;

const EpilogueCase kEpilogueCases[] = {
    {WorkspaceMode::kFull, Inputs::kSmallOffset,
     {kRelu, Residual::kRandom}, true},
    {WorkspaceMode::kFull, Inputs::kSmallOffset,
     {kLeaky, Residual::kRandom, kLeakySlope}, false},
    {WorkspaceMode::kFull, Inputs::kSmallOffset,
     {HIP_GROUP_NORM_ACT_NONE, Residual::kCancel}, false},
    {WorkspaceMode::kFull, Inputs::kSmallOffset,
     {kLeaky, Residual::kCancel, kLeakySlope}, true},
    {WorkspaceMode::kFull, Inputs::kSmallOffset,
     {HIP_GROUP_NORM_ACT_SILU, Residual::kRandom}, false},
    {WorkspaceMode::kFull, Inputs::kSmallOffset,
     {kLeaky, Residual::kNone, kLeakySlope}, false},
    // Relu of a NaN or -0 sum is +0, with and without a residual.
    {WorkspaceMode::kFull, Inputs::kNonFinite, {kRelu, Residual::kNone}, true},
    {WorkspaceMode::kFull, Inputs::kNonFinite,
     {kRelu, Residual::kRandom}, false},
    {WorkspaceMode::kFull, Inputs::kNegativeZero,
     {kRelu, Residual::kCancel}, false},
    // Without a Relu the -0 norm stays -0, alone and plus a -0 residual.
    {WorkspaceMode::kFull, Inputs::kNegativeZero,
     {kLeaky, Residual::kNone, kLeakySlope}, false},
    {WorkspaceMode::kFull, Inputs::kNegativeZero,
     {HIP_GROUP_NORM_ACT_NONE, Residual::kCancel}, false},
    // The fused fallback, the shrunk split and scalar access.
    {WorkspaceMode::kNone, Inputs::kSmallOffset,
     {kRelu, Residual::kRandom}, false},
    {WorkspaceMode::kNone, Inputs::kSmallOffset,
     {kLeaky, Residual::kCancel, kLeakySlope}, false},
    {WorkspaceMode::kNone, Inputs::kNonFinite,
     {kRelu, Residual::kRandom}, false},
    {WorkspaceMode::kNone, Inputs::kNegativeZero,
     {kRelu, Residual::kCancel}, false},
    {WorkspaceMode::kNone, Inputs::kNegativeZero,
     {kLeaky, Residual::kNone, kLeakySlope}, false},
    {WorkspaceMode::kSmall, Inputs::kSmallOffset,
     {kRelu, Residual::kRandom}, false},
    {WorkspaceMode::kSmall, Inputs::kSmallOffset,
     {kLeaky, Residual::kCancel, kLeakySlope}, false},
    {WorkspaceMode::kMisaligned, Inputs::kSmallOffset,
     {kRelu, Residual::kRandom}, false},
    {WorkspaceMode::kMisaligned, Inputs::kSmallOffset,
     {kLeaky, Residual::kCancel, kLeakySlope}, false},
    {WorkspaceMode::kMisaligned, Inputs::kNegativeZero,
     {kLeaky, Residual::kNone, kLeakySlope}, false},
};

template <typename T>
bool run_dtype(const Shape &s, uint64_t seed, int coverage,
               hipStream_t stream) {
  bool ok = true;
  const Epilogue activation{static_cast<int>(seed & 1)};
  // The fallbacks walk the whole tensor per group; keep them to small shapes.
  const bool all_modes = s.min_coverage < 3 || coverage < 3;
  for (int channels_last : {1, 0}) {
    for (Inputs inputs :
         {Inputs::kSmallOffset, Inputs::kLargeOffset, Inputs::kOutliers,
          Inputs::kWideRange, Inputs::kConstantGroup, Inputs::kNonFinite,
          Inputs::kNegativeZero})
      ok = run_case<T>(s, seed, channels_last, WorkspaceMode::kFull, inputs,
                       activation, stream) &&
           ok;
    for (const EpilogueCase &c : kEpilogueCases)
      if (c.mode == WorkspaceMode::kFull && (all_modes || c.every_shape))
        ok = run_case<T>(s, seed, channels_last, c.mode, c.inputs, c.epilogue,
                         stream) &&
             ok;
    if (!all_modes)
      continue;
    for (WorkspaceMode mode : {WorkspaceMode::kNone, WorkspaceMode::kSmall,
                               WorkspaceMode::kMisaligned})
      for (Inputs inputs : {Inputs::kSmallOffset, Inputs::kNegativeZero})
        ok = run_case<T>(s, seed, channels_last, mode, inputs, activation,
                         stream) &&
             ok;
    // The fused fallback has its own variance and apply paths.
    for (Inputs inputs :
         {Inputs::kOutliers, Inputs::kConstantGroup, Inputs::kNonFinite})
      ok = run_case<T>(s, seed, channels_last, WorkspaceMode::kNone, inputs,
                       activation, stream) &&
           ok;
    for (const EpilogueCase &c : kEpilogueCases)
      if (c.mode != WorkspaceMode::kFull)
        ok = run_case<T>(s, seed, channels_last, c.mode, c.inputs, c.epilogue,
                         stream) &&
             ok;
  }
  return ok;
}

// A zero-sized N, C or spatial extent must succeed without touching memory.
template <typename T> bool run_empty(hipStream_t stream) {
  using Info = TypeInfo<T>;
  constexpr Shape kEmpty[] = {
      {0, 32, 16, 8, 1}, {2, 0, 16, 1, 1}, {2, 32, 0, 8, 1}};
  DeviceBytes d_y(kGuardElements * sizeof(T));
  bool ok = true;
  for (const Shape &s : kEmpty)
    for (int channels_last : {1, 0}) {
      HIP_CHECK(hipMemset(d_y.get(), kFillByte, d_y.size()));
      const size_t ws = hip_group_norm_workspace_bytes(
          s.n, s.c, s.spatial, s.groups, channels_last, Info::kDtype);
      int status = hip_group_norm(
          stream, d_y.get(), d_y.get(), d_y.get(), d_y.get(), s.n, s.c,
          s.spatial, s.groups, channels_last, 0, 1e-5f, nullptr, 0,
          Info::kDtype);
      if (status == 0)
        status = hip_group_norm_ex(
            stream, d_y.get(), d_y.get(), d_y.get(), d_y.get(), d_y.get(),
            s.n, s.c, s.spatial, s.groups, channels_last,
            HIP_GROUP_NORM_ACT_LEAKY_RELU, kLeakySlope, 1e-5f, nullptr, 0,
            Info::kDtype);
      HIP_CHECK(hipStreamSynchronize(stream));
      std::vector<unsigned char> out(d_y.size());
      HIP_CHECK(hipMemcpy(out.data(), d_y.get(), out.size(),
                          hipMemcpyDeviceToHost));
      bool untouched = true;
      for (unsigned char b : out)
        untouched = untouched && b == kFillByte;
      const bool pass = status == 0 && untouched;
      std::cout << (pass ? "PASS" : "FAIL") << " empty shape=" << case_shape(s)
                << ' ' << Info::kName << ':'
                << (channels_last ? "nhwc" : "nchw") << " status=" << status
                << " workspace=" << ws << '\n';
      ok = ok && pass;
    }
  return ok;
}

// More than 2^31 elements, so any 32-bit offset arithmetic would wrap.
constexpr Shape kLargeShape = {1, 32, (int64_t(1) << 26) + 3, 8, 3};

// The suite caps the channels-first apply grid at kApplyMaxBlocks blocks,
// above every kShapes entry. This shape's odd spatial forces one value per
// vector, so its apply needs kApplyMaxBlocks + 1 blocks and runs the
// grid-stride kernel that serves tensors past the 32-bit launch limit.
constexpr int64_t kApplyMaxBlocks = int64_t(1) << 17;
constexpr Shape kGridStrideShape = {1, 32, (int64_t(1) << 20) + 3, 8, 1};

// The reference is streamed per group to keep host memory at two copies of
// the tensor in T.
template <typename T>
bool run_large(const Shape &s, const char *label, int channels_last,
               hipStream_t stream) {
  using Info = TypeInfo<T>;
  using LD = long double;
  const int64_t elements = s.n * s.c * s.spatial;
  const int64_t cpg = s.c / s.groups;
  const float epsilon = 1e-5f;
  Rng rng(77);
  std::vector<T> hx(elements), hgamma(s.c), hbeta(s.c);
  for (int64_t c = 0; c < s.c; ++c) {
    const double shift = 4.0 * ((c / cpg) % 3) - 2.0;
    for (int64_t p = 0; p < s.spatial; ++p)
      hx[offset_of(s, channels_last, 0, c, p)] =
          Info::from(shift + rng.uniform());
    hgamma[c] = Info::from(1.0 + 0.5 * rng.uniform());
    hbeta[c] = Info::from(0.25 * rng.uniform());
  }
  DeviceBytes d_x(elements * sizeof(T)), d_y(elements * sizeof(T));
  DeviceBytes d_gamma(s.c * sizeof(T)), d_beta(s.c * sizeof(T));
  HIP_CHECK(hipMemcpy(d_x.get(), hx.data(), d_x.size(), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_gamma.get(), hgamma.data(), d_gamma.size(),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(d_beta.get(), hbeta.data(), d_beta.size(),
                      hipMemcpyHostToDevice));
  const size_t ws_bytes = hip_group_norm_workspace_bytes(
      s.n, s.c, s.spatial, s.groups, channels_last, Info::kDtype);
  DeviceBytes d_ws(ws_bytes);
  const int status = hip_group_norm(
      stream, d_x.get(), d_gamma.get(), d_beta.get(), d_y.get(), s.n, s.c,
      s.spatial, s.groups, channels_last, 0, epsilon,
      ws_bytes ? d_ws.get() : nullptr, ws_bytes, Info::kDtype);
  HIP_CHECK(hipStreamSynchronize(stream));
  std::vector<T> got(elements);
  HIP_CHECK(hipMemcpy(got.data(), d_y.get(), d_y.size(), hipMemcpyDeviceToHost));

  int64_t bad = 0;
  double max_abs = 0.0;
  for (int64_t g = 0; g < s.groups; ++g) {
    const LD count = static_cast<LD>(cpg * s.spatial);
    const LD shift = Info::to(hx[offset_of(s, channels_last, 0, g * cpg, 0)]);
    LD sum = 0.0L;
    for (int64_t c = g * cpg; c < (g + 1) * cpg; ++c)
      for (int64_t p = 0; p < s.spatial; ++p)
        sum += Info::to(hx[offset_of(s, channels_last, 0, c, p)]) - shift;
    const LD mean = shift + sum / count;
    LD sq = 0.0L;
    for (int64_t c = g * cpg; c < (g + 1) * cpg; ++c)
      for (int64_t p = 0; p < s.spatial; ++p) {
        const LD d = Info::to(hx[offset_of(s, channels_last, 0, c, p)]) - mean;
        sq += d * d;
      }
    const LD inv = 1.0L / std::sqrt(sq / count + epsilon);
    for (int64_t c = g * cpg; c < (g + 1) * cpg; ++c) {
      const double gamma = Info::to(hgamma[c]), beta = Info::to(hbeta[c]);
      const double cond =
          static_cast<double>(std::abs(mean) * inv) * std::abs(gamma);
      for (int64_t p = 0; p < s.spatial; ++p) {
        const int64_t o = offset_of(s, channels_last, 0, c, p);
        const double want =
            static_cast<double>((Info::to(hx[o]) - mean) * inv * gamma) + beta;
        const double v = Info::to(got[o]);
        const double d = std::isfinite(v)
                             ? std::abs(v - want)
                             : std::numeric_limits<double>::infinity();
        const double tol = Info::kAtol + Info::kRtol * std::abs(want) +
                           16.0 * Info::kComputeEps * cond;
        bad += !(d <= tol);
        max_abs = std::max(max_abs, d);
      }
    }
  }
  const bool pass = status == 0 && bad == 0;
  std::cout << (pass ? "PASS" : "FAIL") << ' ' << label
            << " shape=" << case_shape(s)
            << ' ' << Info::kName << ':' << (channels_last ? "nhwc" : "nchw")
            << " elements=" << elements << " maxAbs=" << max_abs
            << " bad=" << bad << '\n';
  return pass;
}

struct Options {
  int coverage = 3;
  bool large = false;
  // One explicit case (make test_custom): --n --c --spatial --groups.
  bool custom = false;
  Shape shape = {0, 0, 0, 0, 1};
  int channels_last = 0;
  Epilogue epilogue{HIP_GROUP_NORM_ACT_NONE, Residual::kNone, 0.01f};
  WorkspaceMode mode = WorkspaceMode::kFull;
};

void usage(const char *exe) {
  std::cerr << "usage: " << exe << " [--coverage 1|2|3] [--large]\n"
            << "       " << exe
            << " --n N --c C --spatial HW --groups G [--layout nchw|nhwc]"
               " [--silu 0|1] [--activation none|silu|relu|leaky_relu]"
               " [--residual 0|1] [--alpha SLOPE]"
               " [--workspace split|none|small|misaligned]\n";
}

// Returns false on an unknown, repeated, incomplete or unsupported argument.
bool parse_options(int argc, char **argv, Options *o) {
  std::vector<std::string> seen;
  int64_t *dims[] = {&o->shape.n, &o->shape.c, &o->shape.spatial,
                     &o->shape.groups};
  const char *dim_flags[] = {"--n", "--c", "--spatial", "--groups"};
  bool have_dim[4] = {false, false, false, false};
  bool silu = false;
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (std::find(seen.begin(), seen.end(), argument) != seen.end())
      return false;
    seen.push_back(argument);
    if (argument == "--large") {
      o->large = true;
      continue;
    }
    if (i + 1 >= argc)
      return false;
    const std::string value = argv[++i];
    bool matched = false;
    for (int d = 0; d < 4; ++d)
      if (argument == dim_flags[d]) {
        char *end = nullptr;
        *dims[d] = std::strtoll(value.c_str(), &end, 10);
        if (end == value.c_str() || *end != '\0')
          return false;
        have_dim[d] = matched = o->custom = true;
      }
    if (matched)
      continue;
    if (argument == "--coverage") {
      o->coverage = std::atoi(value.c_str());
    } else if (argument == "--layout") {
      if (value != "nchw" && value != "nhwc")
        return false;
      o->channels_last = value == "nhwc";
      o->custom = true;
    } else if (argument == "--silu") {
      if (value != "0" && value != "1")
        return false;
      silu = value == "1";
      o->custom = true;
    } else if (argument == "--activation") {
      if (value == "none")
        o->epilogue.activation = HIP_GROUP_NORM_ACT_NONE;
      else if (value == "silu")
        o->epilogue.activation = HIP_GROUP_NORM_ACT_SILU;
      else if (value == "relu")
        o->epilogue.activation = HIP_GROUP_NORM_ACT_RELU;
      else if (value == "leaky_relu")
        o->epilogue.activation = HIP_GROUP_NORM_ACT_LEAKY_RELU;
      else
        return false;
      o->custom = true;
    } else if (argument == "--residual") {
      if (value != "0" && value != "1")
        return false;
      o->epilogue.residual =
          value == "1" ? Residual::kRandom : Residual::kNone;
      o->custom = true;
    } else if (argument == "--alpha") {
      char *end = nullptr;
      o->epilogue.alpha = std::strtof(value.c_str(), &end);
      if (end == value.c_str() || *end != '\0' ||
          !std::isfinite(o->epilogue.alpha))
        return false;
      o->custom = true;
    } else if (argument == "--workspace") {
      if (value == "split")
        o->mode = WorkspaceMode::kFull;
      else if (value == "none")
        o->mode = WorkspaceMode::kNone;
      else if (value == "small")
        o->mode = WorkspaceMode::kSmall;
      else if (value == "misaligned")
        o->mode = WorkspaceMode::kMisaligned;
      else
        return false;
      o->custom = true;
    } else {
      return false;
    }
  }
  if (o->coverage < 1 || o->coverage > 3)
    return false;
  // --silu 1 is --activation silu; it combines with no other activation.
  if (silu) {
    if (o->epilogue.activation != HIP_GROUP_NORM_ACT_NONE)
      return false;
    o->epilogue.activation = HIP_GROUP_NORM_ACT_SILU;
  }
  if (!o->custom)
    return true;
  const Shape &s = o->shape;
  return have_dim[0] && have_dim[1] && have_dim[2] && have_dim[3] &&
         s.n >= 1 && s.c >= 1 && s.spatial >= 1 && s.groups >= 1 &&
         s.c % s.groups == 0;
}

} // namespace

int main(int argc, char **argv) try {
  Options options;
  if (!parse_options(argc, argv, &options)) {
    usage(argv[0]);
    return 2;
  }
  const int coverage = options.coverage;
  std::cout << "group_norm " << TypeInfo<Elem>::kName
            << " coverage=" << coverage << '\n';
  hipdnn_ep_test::timing::printTimingMode();

  // The kernel reads the cap once, so it is set before the first launch. The
  // --large and custom runs keep the default to time the production path.
  const bool grid_stride = !options.custom && !options.large;
  if (grid_stride) {
    const std::string cap = std::to_string(kApplyMaxBlocks);
#ifdef _WIN32
    _putenv_s("HIPDNN_EP_GROUPNORM_APPLY_MAX_BLOCKS", cap.c_str());
#else
    setenv("HIPDNN_EP_GROUPNORM_APPLY_MAX_BLOCKS", cap.c_str(), 1);
#endif
  }

  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  if (options.custom) {
    const bool pass = run_case<Elem>(options.shape, 1, options.channels_last,
                                     options.mode, Inputs::kSmallOffset,
                                     options.epilogue, stream);
    HIP_CHECK(hipStreamDestroy(stream));
    std::cout << (pass ? "ALL PASS" : "SOME FAIL") << '\n';
    return pass ? 0 : 1;
  }
  bool all_pass = true;
  uint64_t seed = 0;
  for (const Shape &shape : kShapes) {
    ++seed;
    if (shape.min_coverage > coverage)
      continue;
    all_pass = run_dtype<Elem>(shape, seed, coverage, stream) && all_pass;
  }
  all_pass = run_empty<Elem>(stream) && all_pass;
  if (grid_stride)
    all_pass =
        run_large<Elem>(kGridStrideShape, "grid-stride", 0, stream) && all_pass;
  if (options.large)
    for (int channels_last : {1, 0})
      all_pass =
          run_large<Elem>(kLargeShape, "large", channels_last, stream) &&
          all_pass;
  HIP_CHECK(hipStreamDestroy(stream));

  std::cout << (all_pass ? "ALL PASS" : "SOME FAIL") << '\n';
  return all_pass ? 0 : 1;
} catch (const std::exception &error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 2;
}
