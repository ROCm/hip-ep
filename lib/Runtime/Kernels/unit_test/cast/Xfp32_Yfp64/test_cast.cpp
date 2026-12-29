/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Standalone unit test for hip_cast between f32 and f64, in both directions.
 *
 * Every output is compared bit-exactly with a CPU reference computed in this
 * file: f32 -> f64 is exact, and f64 -> f32 rounds once to nearest even (the
 * host's static_cast<float>, IEEE). A NaN result matches any NaN (payloads
 * may differ).
 *
 * Inputs: a list of special values for each direction, then seeded random
 * values with full mantissas. The f64 specials include values exactly halfway
 * between two f32 values (rounding to even both ways), values just above a
 * halfway point, values that overflow to inf and values that underflow to a
 * signed zero; random f64 inputs have all 52 mantissa bits set at random, so
 * a double rounding or a truncation fails. f32 subnormal inputs and outputs
 * are left out: whether the GPU keeps them is a device denormal-mode
 * property, not a property of this kernel.
 *
 * Each case runs twice with two different fill bytes in the output buffer,
 * which has guard elements on both sides: an element the kernel did not write
 * or a write outside the output fails at least one of the two runs. A case
 * that passes is then timed with the shared UT timer
 * (common/hip_adaptive_timing.h).
 *
 * Usage:
 *   test_cast.exe [--coverage 1|2|3]     built-in sizes (default 3)
 *   test_cast.exe --n <elements> [--seed <seed>]
 *                                        one case of that size per direction;
 *                                        seed defaults to n
 */

#include "hip_custom_kernels.h"

#include <hip/hip_runtime.h>
#include "../../common/hip_adaptive_timing.h"
#include "../../common/ut_case_input.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// ---- Cold-cache timing ----
// The timed launches rotate over copies of the input, so that each launch
// reads it from DRAM as in a model rather than from L2 / the Infinity Cache;
// each copy is read again only after kColdRotationBytes of other copies.
// HIPDNN_KERNEL_UT_WARM=1 times one copy back to back instead. Same scheme as
// the other leaves (e.g. div/Xbf16_Wbf16_Ybf16).
namespace hipdnn_ep_test {
// Several times the largest last-level cache among the targets.
constexpr size_t kColdRotationBytes = size_t(256) << 20;
// Untimed reads before the timed launches, so that the copies' initial fill
// has left the caches.
constexpr size_t kColdSettleBytes = size_t(128) << 20;
// Bounds the copies of inputs of a few KB.
constexpr int kColdMaxCopies = 4096;

inline bool warmTiming() {
  const char* v = std::getenv("HIPDNN_KERNEL_UT_WARM");
  return v && v[0] == '1';
}

// Copies of the buffers one launch reads. Copy 0 is the buffers themselves;
// the others share one allocation.
class ColdCopies {
public:
  struct Part {
    const void* src;
    size_t bytes;
  };

  explicit ColdCopies(std::initializer_list<Part> parts) : parts_(parts) {
    size_t stride = 0;
    for (const Part& p : parts_) {
      offsets_.push_back(stride);
      stride += (p.bytes + 255) & ~size_t(255);
      bytes_ += p.bytes;
    }
    if (warmTiming() || bytes_ == 0) {
      return;
    }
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
    // Copy 1 from the buffers, then double the run of filled copies.
    for (size_t i = 0; i < parts_.size(); ++i) {
      if (parts_[i].bytes) {
        (void)hipMemcpy(part(1, i), parts_[i].src, parts_[i].bytes,
                        hipMemcpyDeviceToDevice);
      }
    }
    for (int filled = 1; filled < count_ - 1;) {
      const int more = std::min(filled, count_ - 1 - filled);
      (void)hipMemcpy(static_cast<char*>(slab_) + stride_ * filled, slab_,
                      stride_ * more, hipMemcpyDeviceToDevice);
      filled += more;
    }
  }
  ~ColdCopies() {
    if (slab_) {
      (void)hipFree(slab_);
    }
  }
  ColdCopies(const ColdCopies&) = delete;
  ColdCopies& operator=(const ColdCopies&) = delete;

  int count() const { return count_; }
  size_t bytes() const { return bytes_; }
  // Part `i` of copy `c`.
  void* part(int c, size_t i) const {
    if (c == 0 || parts_[i].bytes == 0) {
      return const_cast<void*>(parts_[i].src);
    }
    return static_cast<char*>(slab_) + stride_ * (c - 1) + offsets_[i];
  }

private:
  std::vector<Part> parts_;
  std::vector<size_t> offsets_;
  size_t bytes_ = 0;
  size_t stride_ = 0;
  int count_ = 1;
  void* slab_ = nullptr;
};

// Holds the stream until the host sets *release, so that every timed launch is
// queued before the first one runs. Gives up after about 0.25 s.
__global__ void holdStreamKernel(const volatile int* release) {
  for (int spin = 0; spin < (1 << 16) && *release == 0; ++spin) {
    __builtin_amdgcn_s_sleep(127);
  }
}

// Host-mapped, coherent release flag for holdStreamKernel, or null if it is
// unavailable.
inline int* holdReleaseFlag() {
  static int* flag = [] {
    void* p = nullptr;
    return hipHostMalloc(&p, sizeof(int),
                         hipHostMallocMapped | hipHostMallocCoherent) ==
                   hipSuccess
               ? static_cast<int*>(p)
               : nullptr;
  }();
  return flag;
}

// Mean time of one complete hip_cast call; launch(c) uses input copy c. The
// shared UT policy selects the call count.
template <class Launch>
double rotatedMeanMs(hipStream_t stream, const ColdCopies& copies,
                     Launch&& launch) {
  return timing::adaptiveRotatedMeanMs(
      stream, copies, launch, holdReleaseFlag(),
      [&](const int* flag) { holdStreamKernel<<<1, 1, 0, stream>>>(flag); },
      warmTiming(), kColdSettleBytes, "cast_xfp32_yfp64", "hip_cast");
}
} // namespace hipdnn_ep_test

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

constexpr int64_t kGuardElements = 64;
constexpr uint8_t kFillBytes[2] = {0xa5, 0x5a};

float bits_float(uint32_t bits) {
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

double bits_double(uint64_t bits) {
  double d;
  std::memcpy(&d, &bits, sizeof(d));
  return d;
}

uint64_t next_random(uint64_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 7;
  *state ^= *state << 17;
  return *state;
}

// ---- inputs ----------------------------------------------------------------

// f32 bit patterns: +-0, +-inf, NaN, +-1, 1 + 2^-23, +-the largest finite
// value, +-the smallest normal value, 0.1 and 1/3.
constexpr uint32_t kF32Specials[] = {
    0x00000000, 0x80000000, 0x7f800000, 0xff800000, 0x7fc00000,
    0x3f800000, 0xbf800000, 0x3f800001, 0x7f7fffff, 0xff7fffff,
    0x00800000, 0x80800000, 0x3dcccccd, 0x3eaaaaab,
};

// f64 values and what f32 rounding to nearest even makes of them.
const double kF64Specials[] = {
    0.0,
    -0.0,
    INFINITY,
    -INFINITY,
    NAN,
    1.0,
    -1.0,
    // Halfway between 1 and 1 + 2^-23: ties to even, 1.
    1.0 + std::ldexp(1.0, -24),
    // Halfway between 1 + 2^-23 and 1 + 2^-22: ties to even, 1 + 2^-22.
    1.0 + 3.0 * std::ldexp(1.0, -24),
    // Just above the first halfway point: 1 + 2^-23 (a truncation gives 1).
    1.0 + std::ldexp(1.0, -24) + std::ldexp(1.0, -52),
    -(1.0 + std::ldexp(1.0, -24) + std::ldexp(1.0, -52)),
    0.1,
    1.0 / 3.0,
    static_cast<double>(FLT_MAX),
    // Above FLT_MAX but below the halfway point to 2^128: FLT_MAX.
    static_cast<double>(FLT_MAX) * (1.0 + std::ldexp(1.0, -25)),
    // Past the halfway point: inf.
    3.5e38,
    DBL_MAX,
    -DBL_MAX,
    static_cast<double>(FLT_MIN),
    // Below half the smallest f32 subnormal: a zero of the same sign.
    1e-50,
    -1e-50,
};

// A normal f32 with any exponent and a random mantissa.
uint32_t random_f32(uint64_t* state) {
  const uint64_t r = next_random(state);
  const uint32_t sign = static_cast<uint32_t>(r & 1u) << 31;
  const uint32_t exponent = 1 + static_cast<uint32_t>((r >> 1) % 254);
  const uint32_t mantissa = static_cast<uint32_t>(r >> 16) & 0x7fffffu;
  return sign | (exponent << 23) | mantissa;
}

// An f64 with unbiased exponent in [-125, 127] and a full random mantissa, so
// its f32 rounding is normal or inf.
double random_f64(uint64_t* state) {
  const uint64_t r = next_random(state);
  const uint64_t sign = (r & 1u) << 63;
  const uint64_t exponent = 1023 - 125 + (r >> 1) % 253;
  const uint64_t mantissa = next_random(state) & ((uint64_t{1} << 52) - 1);
  return bits_double(sign | (exponent << 52) | mantissa);
}

enum class Direction { F32ToF64, F64ToF32 };

struct Operands {
  std::vector<uint8_t> in, want;
  size_t in_size = 0, out_size = 0;
  int in_dtype = 0, out_dtype = 0;
  std::string label;
};

bool f32_subnormal(float f) { return f != 0.0f && std::fabs(f) < FLT_MIN; }

// The first elements are the special values, the rest random. A smaller n
// keeps a prefix.
Operands make_operands(Direction direction, int64_t n, uint64_t seed) {
  Operands o;
  uint64_t state = seed * 0x9E3779B97F4A7C15ull + 1;
  if (direction == Direction::F32ToF64) {
    o.in_size = sizeof(float);
    o.out_size = sizeof(double);
    o.in_dtype = HIP_DTYPE_FLOAT32;
    o.out_dtype = HIP_DTYPE_FLOAT64;
    o.label = "f32_to_f64";
    std::vector<float> in;
    std::vector<double> want;
    for (int64_t i = 0; i < n; ++i) {
      const size_t k = static_cast<size_t>(i);
      const float f = k < sizeof(kF32Specials) / sizeof(kF32Specials[0])
                          ? bits_float(kF32Specials[k])
                          : bits_float(random_f32(&state));
      in.push_back(f);
      want.push_back(static_cast<double>(f));
    }
    o.in.resize(in.size() * sizeof(float));
    o.want.resize(want.size() * sizeof(double));
    std::memcpy(o.in.data(), in.data(), o.in.size());
    std::memcpy(o.want.data(), want.data(), o.want.size());
  } else {
    o.in_size = sizeof(double);
    o.out_size = sizeof(float);
    o.in_dtype = HIP_DTYPE_FLOAT64;
    o.out_dtype = HIP_DTYPE_FLOAT32;
    o.label = "f64_to_f32";
    std::vector<double> in;
    std::vector<float> want;
    size_t special = 0;
    const size_t special_count = sizeof(kF64Specials) / sizeof(kF64Specials[0]);
    while (static_cast<int64_t>(in.size()) < n) {
      const double d = special < special_count ? kF64Specials[special++]
                                               : random_f64(&state);
      const float f = static_cast<float>(d);
      if (f32_subnormal(f)) {
        continue;
      }
      in.push_back(d);
      want.push_back(f);
    }
    o.in.resize(in.size() * sizeof(double));
    o.want.resize(want.size() * sizeof(float));
    std::memcpy(o.in.data(), in.data(), o.in.size());
    std::memcpy(o.want.data(), want.data(), o.want.size());
  }
  return o;
}

// The f32 or f64 element at p, as text.
std::string element_text(const uint8_t* p, size_t size) {
  char buffer[64];
  if (size == sizeof(float)) {
    float f;
    std::memcpy(&f, p, sizeof(f));
    std::snprintf(buffer, sizeof(buffer), "%.9g", f);
  } else {
    double d;
    std::memcpy(&d, p, sizeof(d));
    std::snprintf(buffer, sizeof(buffer), "%.17g", d);
  }
  return buffer;
}

bool element_is_nan(const uint8_t* p, size_t size) {
  if (size == sizeof(float)) {
    float f;
    std::memcpy(&f, p, sizeof(f));
    return std::isnan(f);
  }
  double d;
  std::memcpy(&d, p, sizeof(d));
  return std::isnan(d);
}

// ---- device helpers --------------------------------------------------------

class DeviceBytes {
public:
  explicit DeviceBytes(size_t bytes) {
    HIP_CHECK(hipMalloc(reinterpret_cast<void**>(&data_),
                        std::max<size_t>(bytes, 1)));
  }
  ~DeviceBytes() { (void)hipFree(data_); }
  DeviceBytes(const DeviceBytes&) = delete;
  DeviceBytes& operator=(const DeviceBytes&) = delete;
  uint8_t* get() { return data_; }

private:
  uint8_t* data_ = nullptr;
};

void upload(uint8_t* device, const void* host, size_t bytes) {
  HIP_CHECK(hipMemcpy(device, host, bytes, hipMemcpyHostToDevice));
}

std::vector<uint8_t> download(uint8_t* device, size_t bytes) {
  std::vector<uint8_t> host(bytes);
  HIP_CHECK(hipMemcpy(host.data(), device, bytes, hipMemcpyDeviceToHost));
  return host;
}

// ---- results.csv -----------------------------------------------------------

// Tiny out/results.csv writer (op,leaf,arch,mode,shape,config,time_ms,relL2,
// verdict), opt-in via HIPDNN_RESULTS_CSV (set by the Makefile/controller).
struct CsvRow {
  std::string shape, config;
  double time_ms = 0.0;
  double rel_l2 = 0.0;
  std::string verdict;
};
class CsvWriter {
public:
  CsvWriter() {
    const char* path = std::getenv("HIPDNN_RESULTS_CSV");
    if (!path || !path[0]) {
      return;
    }
    path_ = path;
    bool need_header = true;
    if (FILE* probe = std::fopen(path_.c_str(), "rb")) {
      std::fseek(probe, 0, SEEK_END);
      need_header = std::ftell(probe) == 0;
      std::fclose(probe);
    }
    f_ = std::fopen(path_.c_str(), "a");
    if (f_ && need_header) {
      std::fprintf(f_, "op,leaf,arch,mode,shape,config,time_ms,relL2,verdict\n");
      std::fflush(f_);
    }
  }
  ~CsvWriter() {
    if (f_) {
      std::fclose(f_);
    }
  }
  void write(const CsvRow& r) {
    if (!f_) {
      return;
    }
    std::fprintf(f_, "%s,%s,%s,%s,%s,%s,%.6f,%.6e,%s\n",
                 env_or("HIPDNN_RESULTS_OP", "cast"),
                 env_or("HIPDNN_RESULTS_LEAF", "unknown"),
                 env_or("HIPDNN_RESULTS_ARCH", "unknown"),
                 env_or("HIPDNN_RESULTS_MODE", "unknown"), r.shape.c_str(),
                 r.config.c_str(), r.time_ms, r.rel_l2, r.verdict.c_str());
    std::fflush(f_);
  }

private:
  static const char* env_or(const char* name, const char* dflt) {
    const char* v = std::getenv(name);
    return (v && v[0]) ? v : dflt;
  }
  std::string path_;
  FILE* f_ = nullptr;
};

// One case's results.csv row, written when it goes out of scope so that a
// case returning early still reports FAIL. relL2 is 0 on PASS (bit-exact)
// and 1 on FAIL; this leaf only counts mismatching elements. finish() binds a
// timed PASS to its UT_TIMING record, so the case's timing::CaseScope must be
// alive when it is called.
struct ResultRow {
  CsvRow row;
  explicit ResultRow(std::string shape) {
    row.shape = std::move(shape);
    row.config = "fixed:cast";
    row.rel_l2 = 1.0;
    row.verdict = "FAIL";
  }
  ResultRow(const ResultRow&) = delete;
  ResultRow& operator=(const ResultRow&) = delete;
  ~ResultRow() { CsvWriter().write(row); }
  void finish(bool pass, double time_ms) {
    row.rel_l2 = pass ? 0.0 : 1.0;
    row.verdict = pass ? "PASS" : "FAIL";
    row.time_ms = time_ms;
    hipdnn_ep_test::timing::emitCsvBinding(row.shape, row.config, row.verdict,
                                           row.rel_l2, row.time_ms);
  }
};

// ---- cases -----------------------------------------------------------------

// Every element must match the reference bit for bit (any NaN for a NaN
// reference) and nothing outside the output is written. A passing case is
// then timed.
bool run_cast_case(Direction direction, int64_t n, uint64_t seed,
                   hipStream_t stream) {
  const Operands o = make_operands(direction, n, seed);
  std::string name = o.label + "_n" + std::to_string(n);
  if (seed != static_cast<uint64_t>(n)) {
    name += "_seed" + std::to_string(seed);
  }
  hipdnn_ep_test::timing::CaseScope timing_case("cast/Xfp32_Yfp64", name,
                                                "hip_cast");
  ResultRow result(name);
  const size_t in_bytes = hipdnn_ep_test::input::bytes(
      {static_cast<uint64_t>(n)}, o.in_size);
  DeviceBytes d_in(in_bytes);
  upload(d_in.get(), o.in.data(), in_bytes);
  const size_t guard_bytes = kGuardElements * o.out_size;
  const size_t data_bytes = static_cast<size_t>(n) * o.out_size;
  const size_t out_bytes = data_bytes + 2 * guard_bytes;
  DeviceBytes d_out(out_bytes);

  bool pass = true;
  for (uint8_t fill : kFillBytes) {
    const std::vector<uint8_t> filled(out_bytes, fill);
    upload(d_out.get(), filled.data(), out_bytes);
    const int status =
        hip_cast(reinterpret_cast<void*>(stream), d_in.get(),
                 d_out.get() + guard_bytes, n, o.in_dtype, o.out_dtype);
    if (status != 0) {
      std::cout << "FAIL " << name << " hip_cast returned " << status << '\n';
      return false;
    }
    HIP_CHECK(hipStreamSynchronize(stream));
    const std::vector<uint8_t> out = download(d_out.get(), out_bytes);

    bool guards_ok = true;
    for (size_t b = 0; b < guard_bytes; ++b) {
      guards_ok = guards_ok && out[b] == fill &&
                  out[out_bytes - guard_bytes + b] == fill;
    }
    int64_t mismatches = 0;
    int64_t first = -1;
    for (int64_t i = 0; i < n; ++i) {
      const uint8_t* got = out.data() + guard_bytes + i * o.out_size;
      const uint8_t* want = o.want.data() + i * o.out_size;
      if (std::memcmp(got, want, o.out_size) == 0 ||
          (element_is_nan(want, o.out_size) &&
           element_is_nan(got, o.out_size))) {
        continue;
      }
      if (first < 0) {
        first = i;
      }
      ++mismatches;
    }
    const bool ok = guards_ok && mismatches == 0;
    if (!ok) {
      std::printf("FAIL %s fill=0x%02x mismatches=%lld guards=%s", name.c_str(),
                  fill, static_cast<long long>(mismatches),
                  guards_ok ? "PASS" : "FAIL");
      if (first >= 0) {
        std::printf(
            " first=%lld in=%s got=%s want=%s", static_cast<long long>(first),
            element_text(o.in.data() + first * o.in_size, o.in_size).c_str(),
            element_text(out.data() + guard_bytes + first * o.out_size,
                         o.out_size)
                .c_str(),
            element_text(o.want.data() + first * o.out_size, o.out_size)
                .c_str());
      }
      std::printf("\n");
    }
    pass = pass && ok;
  }

  double time_ms = 0.0;
  if (pass) {
    const hipdnn_ep_test::ColdCopies inputs({{d_in.get(), in_bytes}});
    time_ms = hipdnn_ep_test::rotatedMeanMs(stream, inputs, [&](int c) {
      return hip_cast(reinterpret_cast<void*>(stream), inputs.part(c, 0),
                      d_out.get() + guard_bytes, n, o.in_dtype, o.out_dtype);
    });
    std::printf("PASS %s time_ms=%.6f\n", name.c_str(), time_ms);
  }
  result.finish(pass, time_ms);
  return pass;
}

// A pair hip_cast has no conversion for (f16 -> f64) must return -1 and
// leave the output untouched. Not timed.
bool run_unsupported_case(hipStream_t stream) {
  const int64_t n = 257;
  const std::string name = "unsupported_f16_to_f64";
  hipdnn_ep_test::timing::CaseScope timing_case("cast/Xfp32_Yfp64", name,
                                                "hip_cast");
  ResultRow result(name);
  const size_t in_bytes = static_cast<size_t>(n) * 2;
  const size_t out_bytes = static_cast<size_t>(n) * sizeof(double);
  DeviceBytes d_in(in_bytes);
  HIP_CHECK(hipMemset(d_in.get(), 0, in_bytes));
  DeviceBytes d_out(out_bytes);
  const std::vector<uint8_t> filled(out_bytes, kFillBytes[0]);
  upload(d_out.get(), filled.data(), filled.size());
  const int status = hip_cast(reinterpret_cast<void*>(stream), d_in.get(),
                              d_out.get(), n, HIP_DTYPE_FLOAT16,
                              HIP_DTYPE_FLOAT64);
  HIP_CHECK(hipStreamSynchronize(stream));
  const std::vector<uint8_t> out = download(d_out.get(), filled.size());
  const bool untouched = out == filled;
  const bool pass = status == -1 && untouched;
  std::cout << (pass ? "PASS " : "FAIL ") << name << " status=" << status
            << " output_untouched=" << (untouched ? "yes" : "no")
            << " (an 'unsupported conversion' message above is expected)\n";
  result.finish(pass, 0.0);
  return pass;
}

struct Size {
  int64_t n;
  int min_coverage;
};

// 257 ends in a partial 256-thread block and holds every special value; 256
// is exactly one block; the last one is a large tensor.
constexpr Size kSizes[] = {
    {257, 1}, {70001, 1}, {256, 2}, {1048579, 3},
};

constexpr Direction kDirections[] = {Direction::F32ToF64, Direction::F64ToF32};

struct Options {
  int coverage = 3;
  bool custom = false;
  int64_t n = 257;
  uint64_t seed = 0;
};

// Throws std::invalid_argument on an unknown, incomplete or out-of-range
// argument.
Options parse_options(int argc, char** argv) {
  using hipdnn_ep_test::input::integer;
  using hipdnn_ep_test::input::value;
  Options o;
  const char* env = std::getenv("HIPDNN_UT_COVERAGE");
  if (env && env[0]) {
    o.coverage = static_cast<int>(integer(env, "HIPDNN_UT_COVERAGE", 1, 3));
  }
  bool seed_set = false;
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument == "--coverage") {
      o.coverage = static_cast<int>(integer(value(argc, argv, i), "coverage", 1, 3));
    } else if (argument == "--n") {
      o.n = integer(value(argc, argv, i), "n");
      o.custom = true;
    } else if (argument == "--seed") {
      o.seed = static_cast<uint64_t>(integer(value(argc, argv, i), "seed", 0));
      seed_set = true;
      o.custom = true;
    } else {
      throw std::invalid_argument(
          "unknown argument " + argument +
          "; usage: [--coverage 1|2|3] | [--n <elements>] [--seed <seed>]");
    }
  }
  if (!seed_set) {
    o.seed = static_cast<uint64_t>(o.n);
  }
  return o;
}

int run(int argc, char** argv) {
  const Options options = parse_options(argc, argv);
  hipdnn_ep_test::timing::printTimingMode();

  hipStream_t stream = nullptr;
  HIP_CHECK(hipStreamCreate(&stream));
  bool all_pass = true;
  if (options.custom) {
    std::cout << "cast custom case: n=" << options.n
              << " seed=" << options.seed << " (f32 -> f64 and f64 -> f32)\n";
    for (Direction direction : kDirections) {
      all_pass =
          run_cast_case(direction, options.n, options.seed, stream) && all_pass;
    }
  } else {
    int size_count = 0;
    for (const Size& size : kSizes) {
      size_count += size.min_coverage <= options.coverage ? 1 : 0;
    }
    std::cout << "cast coverage=" << options.coverage << " -> running "
              << size_count
              << " size(s) x 2 directions (f32 -> f64, f64 -> f32) + 1 "
                 "unsupported case = "
              << size_count * 2 + 1 << " cast cases\n";
    for (const Size& size : kSizes) {
      if (size.min_coverage > options.coverage) {
        continue;
      }
      for (Direction direction : kDirections) {
        all_pass = run_cast_case(direction, size.n,
                                 static_cast<uint64_t>(size.n), stream) &&
                   all_pass;
      }
    }
    all_pass = run_unsupported_case(stream) && all_pass;
  }
  HIP_CHECK(hipStreamDestroy(stream));

  std::cout << (all_pass ? "ALL PASS" : "SOME FAIL") << '\n';
  return all_pass ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::invalid_argument& error) {
    std::cerr << "invalid UT input: " << error.what() << '\n';
    return 2;
  } catch (const std::exception& error) {
    std::cerr << "FAIL " << error.what() << '\n';
    return 1;
  }
}
