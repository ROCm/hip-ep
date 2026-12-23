/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Standalone unit test for hip_elementwise_binary_bcast (Add / Mul / Min /
 * Max / Div) with f64 lhs, rhs and output.
 *
 * Every output is compared bit-exactly with a CPU reference computed in this
 * file in double. Add, Mul and Div are single IEEE operations, so the GPU
 * result must match to the last bit; an f32 intermediate anywhere in the kernel
 * fails almost every random case. Min and Max follow the ORT CPU EP: a NaN in
 * either operand gives NaN, and when the operands compare equal the result is
 * rhs, so Min(+0, -0) = -0 and Min(-0, +0) = +0 (signed zeros are compared
 * bit for bit). A NaN result matches any NaN (payloads may differ).
 *
 * Inputs: the first elements of each operand are a list of f64 special values
 * (signed zeros, infinities, NaN, values that differ from 1 only beyond f32
 * precision, the largest finite value), then seeded random values with full
 * 52-bit mantissas. Every operand is a normal number, zero, inf or NaN, and so
 * is every sum, product, min and max. A quotient can be subnormal (x / DBL_MAX);
 * it also passes as a zero of the same sign, because whether the GPU keeps f64
 * subnormals is a device denormal-mode property, not a property of this kernel.
 *
 * Shapes: equal shapes (the flat kernel) and broadcasts of a scalar on either
 * side, of one axis, of the last axis and of several axes on both sides at
 * once (the 4-D broadcast kernel).
 *
 * Three small hip_expand cases with f64 elements follow the elementwise ones:
 * wrap_div expands an f64 operand through it when the broadcast output exceeds
 * the native kernel's 32-bit index range, a size too large to run here. Each
 * output element must be bit-identical to the broadcast input.
 *
 * Each case runs twice with two different fill bytes in the output buffer,
 * which has guard elements on both sides: an element the kernel did not write
 * or a write outside the output fails at least one of the two runs. A case
 * that passes is then timed with the shared UT timer
 * (common/hip_adaptive_timing.h).
 *
 * Usage:
 *   test_elementwise_binary.exe [--coverage 1|2|3]   built-in cases (default 3)
 *   test_elementwise_binary.exe --lhs NxCxHxW --rhs NxCxHxW
 *                               [--op add|mul|min|max|div] [--seed <seed>]
 *                                        one case; seed defaults to the output
 *                                        volume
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
#include <iterator>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// ---- Cold-cache timing ----
// The timed launches rotate over copies of the two inputs, so that each launch
// reads them from DRAM as in a model rather than from L2 / the Infinity Cache;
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

// Mean time of one complete hip_elementwise_binary_bcast call; launch(c) uses
// input copy c. The shared UT policy selects the call count.
template <class Launch>
double rotatedMeanMs(hipStream_t stream, const ColdCopies& copies,
                     Launch&& launch) {
  return timing::adaptiveRotatedMeanMs(
      stream, copies, launch, holdReleaseFlag(),
      [&](const int* flag) { holdStreamKernel<<<1, 1, 0, stream>>>(flag); },
      warmTiming(), kColdSettleBytes, "elementwise_binary_xfp64_wfp64_yfp64",
      "hip_elementwise_binary_bcast");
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
constexpr const char* kOpNames[] = {"add", "mul", "min", "max", "div"};
constexpr int kOpCount = 5;

uint64_t double_bits(double d) {
  uint64_t bits;
  std::memcpy(&bits, &d, sizeof(bits));
  return bits;
}

double bits_double(uint64_t bits) {
  double d;
  std::memcpy(&d, &bits, sizeof(d));
  return d;
}

// ---- reference -------------------------------------------------------------

// op as hip_elementwise_binary_bcast: 0 = add, 1 = mul, 2 = min, 3 = max,
// 4 = div. Min/Max as the ORT CPU EP: NaN wins, and equal operands give rhs.
double reference(int op, double a, double b) {
  switch (op) {
  case 0:
    return a + b;
  case 1:
    return a * b;
  case 4:
    return a / b;
  default:
    if (std::isnan(a)) {
      return a;
    }
    if (std::isnan(b) || a == b) {
      return b;
    }
    return (op == 2) == (a < b) ? a : b;
  }
}

// ---- inputs ----------------------------------------------------------------

// 1 + 2^-40 and 1 + 2^-52 round to 1 in f32, and 1 - 2^-30 to 1 as well, so an
// f32 intermediate changes every result they take part in. The products and
// sums of any two of these values are normal, zero, inf or NaN.
const double kSpecials[] = {
    1.0 + std::ldexp(1.0, -40),
    0.0,
    -0.0,
    INFINITY,
    -INFINITY,
    NAN,
    1.0,
    -1.0,
    2.0,
    3.0,
    0.1,
    1.0 / 3.0,
    1.0 + std::ldexp(1.0, -52),
    -(1.0 - std::ldexp(1.0, -30)),
    DBL_MAX,
    -DBL_MAX,
    1e300,
    1e-100,
};
constexpr int kSpecialCount = sizeof(kSpecials) / sizeof(kSpecials[0]);

uint64_t next_random(uint64_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 7;
  *state ^= *state << 17;
  return *state;
}

// A normal f64 with unbiased exponent in [-200, 200] and a full random
// mantissa, so sums and products of two of them stay normal.
double random_double(uint64_t* state) {
  const uint64_t r = next_random(state);
  const uint64_t sign = (r & 1u) << 63;
  const uint64_t exponent = 1023 - 200 + (r >> 1) % 401;
  const uint64_t mantissa = next_random(state) & ((uint64_t{1} << 52) - 1);
  return bits_double(sign | (exponent << 52) | mantissa);
}

struct Shape4 {
  int64_t d[4];
  int64_t volume() const { return d[0] * d[1] * d[2] * d[3]; }
  std::string text() const {
    return std::to_string(d[0]) + "x" + std::to_string(d[1]) + "x" +
           std::to_string(d[2]) + "x" + std::to_string(d[3]);
  }
};

// Per-axis broadcast of lhs and rhs. Throws std::invalid_argument when an
// axis has two different extents and neither is 1.
Shape4 broadcast_shape(const Shape4& lhs, const Shape4& rhs) {
  Shape4 out{};
  for (int i = 0; i < 4; ++i) {
    if (lhs.d[i] != rhs.d[i] && lhs.d[i] != 1 && rhs.d[i] != 1) {
      throw std::invalid_argument("lhs " + lhs.text() + " and rhs " +
                                  rhs.text() + " do not broadcast");
    }
    out.d[i] = std::max(lhs.d[i], rhs.d[i]);
  }
  return out;
}

// Offset into an operand of the given shape for output coordinate `index`.
int64_t operand_offset(const Shape4& operand, const Shape4& out, int64_t index) {
  int64_t offset = 0;
  int64_t stride = 1;
  for (int i = 3; i >= 0; --i) {
    const int64_t coord = index % out.d[i];
    index /= out.d[i];
    if (operand.d[i] != 1) {
      offset += coord * stride;
    }
    stride *= operand.d[i];
  }
  return offset;
}

struct Operands {
  std::vector<double> lhs, rhs;
};

// Equal shapes: the first elements are every special pair (lhs-major), the
// rest random. Broadcast shapes: the first elements of each operand walk the
// specials (rhs in a different order), the rest are random, so a scalar lhs
// is 1 + 2^-40 and a scalar rhs is 1 + 2^-52.
Operands make_operands(const Shape4& lhs, const Shape4& rhs, uint64_t seed) {
  Operands o;
  const int64_t nl = lhs.volume();
  const int64_t nr = rhs.volume();
  o.lhs.reserve(nl);
  o.rhs.reserve(nr);
  uint64_t state = seed * 0x9E3779B97F4A7C15ull + 1;
  const bool equal = std::equal(lhs.d, lhs.d + 4, rhs.d);
  if (equal) {
    for (int a = 0; a < kSpecialCount; ++a) {
      for (int b = 0; b < kSpecialCount; ++b) {
        if (static_cast<int64_t>(o.lhs.size()) < nl) {
          o.lhs.push_back(kSpecials[a]);
          o.rhs.push_back(kSpecials[b]);
        }
      }
    }
  } else {
    for (int i = 0; i < kSpecialCount; ++i) {
      if (static_cast<int64_t>(o.lhs.size()) < nl) {
        o.lhs.push_back(kSpecials[i]);
      }
      if (static_cast<int64_t>(o.rhs.size()) < nr) {
        o.rhs.push_back(kSpecials[(i * 5 + 12) % kSpecialCount]);
      }
    }
  }
  while (static_cast<int64_t>(o.lhs.size()) < nl) {
    o.lhs.push_back(random_double(&state));
  }
  while (static_cast<int64_t>(o.rhs.size()) < nr) {
    o.rhs.push_back(random_double(&state));
  }
  return o;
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
                 env_or("HIPDNN_RESULTS_OP", "elementwise_binary"),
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
    row.config = "fixed:elementwise";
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

// f64 op f64 -> f64: every element must match the reference bit for bit (any
// NaN for a NaN reference) and nothing outside the output is written. A
// passing case is then timed.
bool run_case(int op, const Shape4& lhs, const Shape4& rhs, uint64_t seed,
              bool default_seed, hipStream_t stream) {
  const Shape4 out = broadcast_shape(lhs, rhs);
  std::string name = std::string("f64_") + kOpNames[op] + "_" + lhs.text() +
                     "_by_" + rhs.text();
  if (!default_seed) {
    name += "_seed" + std::to_string(seed);
  }
  hipdnn_ep_test::timing::CaseScope timing_case(
      "elementwise_binary/Xfp64_Wfp64_Yfp64", name,
      "hip_elementwise_binary_bcast");
  ResultRow result(name);
  const Operands o = make_operands(lhs, rhs, seed);
  const int64_t n = out.volume();
  std::vector<double> want(n);
  for (int64_t i = 0; i < n; ++i) {
    want[i] = reference(op, o.lhs[operand_offset(lhs, out, i)],
                        o.rhs[operand_offset(rhs, out, i)]);
  }

  const size_t lhs_bytes = hipdnn_ep_test::input::bytes(
      {static_cast<uint64_t>(lhs.volume())}, sizeof(double));
  const size_t rhs_bytes = hipdnn_ep_test::input::bytes(
      {static_cast<uint64_t>(rhs.volume())}, sizeof(double));
  DeviceBytes d_lhs(lhs_bytes);
  DeviceBytes d_rhs(rhs_bytes);
  upload(d_lhs.get(), o.lhs.data(), lhs_bytes);
  upload(d_rhs.get(), o.rhs.data(), rhs_bytes);
  const size_t guard_bytes = kGuardElements * sizeof(double);
  const size_t data_bytes = static_cast<size_t>(n) * sizeof(double);
  const size_t out_bytes = data_bytes + 2 * guard_bytes;
  DeviceBytes d_out(out_bytes);

  bool pass = true;
  for (uint8_t fill : kFillBytes) {
    const std::vector<uint8_t> filled(out_bytes, fill);
    upload(d_out.get(), filled.data(), out_bytes);
    const int status = hip_elementwise_binary_bcast(
        reinterpret_cast<void*>(stream), d_lhs.get(), d_rhs.get(),
        d_out.get() + guard_bytes, lhs.d, rhs.d, out.d, op, HIP_DTYPE_FLOAT64);
    if (status != 0) {
      std::cout << "FAIL " << name << " hip_elementwise_binary_bcast returned "
                << status << '\n';
      return false;
    }
    HIP_CHECK(hipStreamSynchronize(stream));
    const std::vector<uint8_t> got_bytes = download(d_out.get(), out_bytes);

    bool guards_ok = true;
    for (size_t b = 0; b < guard_bytes; ++b) {
      guards_ok = guards_ok && got_bytes[b] == fill &&
                  got_bytes[out_bytes - guard_bytes + b] == fill;
    }
    int64_t mismatches = 0;
    int64_t first = -1;
    double first_got = 0.0;
    for (int64_t i = 0; i < n; ++i) {
      double got;
      std::memcpy(&got, got_bytes.data() + guard_bytes + i * sizeof(double),
                  sizeof(got));
      if (double_bits(got) == double_bits(want[i]) ||
          (std::isnan(want[i]) && std::isnan(got))) {
        continue;
      }
      // A quotient such as 1 / DBL_MAX is subnormal; the device denormal mode
      // decides whether it is kept or flushed to a zero of the same sign.
      if (std::fpclassify(want[i]) == FP_SUBNORMAL && got == 0.0 &&
          std::signbit(got) == std::signbit(want[i])) {
        continue;
      }
      if (first < 0) {
        first = i;
        first_got = got;
      }
      ++mismatches;
    }
    const bool ok = guards_ok && mismatches == 0;
    if (!ok) {
      std::printf("FAIL %s fill=0x%02x mismatches=%lld guards=%s", name.c_str(),
                  fill, static_cast<long long>(mismatches),
                  guards_ok ? "PASS" : "FAIL");
      if (first >= 0) {
        std::printf(" first=%lld lhs=%.17g rhs=%.17g got=%.17g want=%.17g",
                    static_cast<long long>(first),
                    o.lhs[operand_offset(lhs, out, first)],
                    o.rhs[operand_offset(rhs, out, first)], first_got,
                    want[first]);
      }
      std::printf("\n");
    }
    pass = pass && ok;
  }

  double time_ms = 0.0;
  if (pass) {
    const hipdnn_ep_test::ColdCopies inputs(
        {{d_lhs.get(), lhs_bytes}, {d_rhs.get(), rhs_bytes}});
    time_ms = hipdnn_ep_test::rotatedMeanMs(stream, inputs, [&](int c) {
      return hip_elementwise_binary_bcast(
          reinterpret_cast<void*>(stream), inputs.part(c, 0), inputs.part(c, 1),
          d_out.get() + guard_bytes, lhs.d, rhs.d, out.d, op,
          HIP_DTYPE_FLOAT64);
    });
    std::printf("PASS %s time_ms=%.6f\n", name.c_str(), time_ms);
  }
  result.finish(pass, time_ms);
  return pass;
}

// A dtype the kernel has no path for must return -1 and leave the output
// untouched. Not timed.
bool run_unsupported_case(hipStream_t stream) {
  const Shape4 shape{{1, 1, 1, 257}};
  const size_t n = static_cast<size_t>(shape.volume());
  const std::string name = "unsupported_i8_add";
  hipdnn_ep_test::timing::CaseScope timing_case(
      "elementwise_binary/Xfp64_Wfp64_Yfp64", name,
      "hip_elementwise_binary_bcast");
  ResultRow result(name);
  DeviceBytes d_lhs(n);
  DeviceBytes d_rhs(n);
  HIP_CHECK(hipMemset(d_lhs.get(), 1, n));
  HIP_CHECK(hipMemset(d_rhs.get(), 1, n));
  DeviceBytes d_out(n);
  const std::vector<uint8_t> filled(n, kFillBytes[0]);
  upload(d_out.get(), filled.data(), filled.size());
  const int status = hip_elementwise_binary_bcast(
      reinterpret_cast<void*>(stream), d_lhs.get(), d_rhs.get(), d_out.get(),
      shape.d, shape.d, shape.d, 0, HIP_DTYPE_INT8);
  HIP_CHECK(hipStreamSynchronize(stream));
  const std::vector<uint8_t> out = download(d_out.get(), filled.size());
  const bool untouched = out == filled;
  const bool pass = status == -1 && untouched;
  std::cout << (pass ? "PASS " : "FAIL ") << name << " status=" << status
            << " output_untouched=" << (untouched ? "yes" : "no")
            << " (an 'unsupported dtype' message above is expected)\n";
  result.finish(pass, 0.0);
  return pass;
}

// hip_expand with f64 elements. wrap_div expands an f64 operand through it when
// the broadcast output exceeds the 32-bit index range of the native kernel, a
// size no unit test can allocate, so the same call is checked here on small
// shapes. The kernel only copies, so every element must be bit-identical to the
// broadcast input, NaN payloads and signed zeros included. Each output has
// more than 256 elements and is not a multiple of 256, so the launch spans
// several blocks with a partial last one.
bool run_expand_case(const Shape4& in, const Shape4& out, hipStream_t stream) {
  const std::string name = "f64_expand_" + in.text() + "_to_" + out.text();
  hipdnn_ep_test::timing::CaseScope timing_case(
      "elementwise_binary/Xfp64_Wfp64_Yfp64", name, "hip_expand");
  ResultRow result(name);
  const std::vector<double> input =
      make_operands(in, in, static_cast<uint64_t>(out.volume())).lhs;
  const size_t in_bytes = input.size() * sizeof(double);
  const int64_t n = out.volume();
  DeviceBytes d_in(in_bytes);
  upload(d_in.get(), input.data(), in_bytes);
  const size_t guard_bytes = kGuardElements * sizeof(double);
  const size_t data_bytes = static_cast<size_t>(n) * sizeof(double);
  const size_t out_bytes = data_bytes + 2 * guard_bytes;
  DeviceBytes d_out(out_bytes);

  bool pass = true;
  for (uint8_t fill : kFillBytes) {
    const std::vector<uint8_t> filled(out_bytes, fill);
    upload(d_out.get(), filled.data(), out_bytes);
    const int status = hip_expand(reinterpret_cast<void*>(stream), d_in.get(),
                                  d_out.get() + guard_bytes, in.d, 4, out.d, 4,
                                  HIP_DTYPE_FLOAT64);
    if (status != 0) {
      std::cout << "FAIL " << name << " hip_expand returned " << status << '\n';
      return false;
    }
    HIP_CHECK(hipStreamSynchronize(stream));
    const std::vector<uint8_t> got_bytes = download(d_out.get(), out_bytes);

    bool guards_ok = true;
    for (size_t b = 0; b < guard_bytes; ++b) {
      guards_ok = guards_ok && got_bytes[b] == fill &&
                  got_bytes[out_bytes - guard_bytes + b] == fill;
    }
    int64_t mismatches = 0;
    for (int64_t i = 0; i < n; ++i) {
      double got;
      std::memcpy(&got, got_bytes.data() + guard_bytes + i * sizeof(double),
                  sizeof(got));
      mismatches += double_bits(got) !=
                    double_bits(input[operand_offset(in, out, i)]);
    }
    const bool ok = guards_ok && mismatches == 0;
    if (!ok) {
      std::printf("FAIL %s fill=0x%02x mismatches=%lld guards=%s\n",
                  name.c_str(), fill, static_cast<long long>(mismatches),
                  guards_ok ? "PASS" : "FAIL");
    }
    pass = pass && ok;
  }
  if (pass) {
    std::printf("PASS %s\n", name.c_str());
  }
  result.finish(pass, 0.0);
  return pass;
}

struct ShapeCase {
  Shape4 lhs, rhs;
  int min_coverage;
};

// Equal shapes take the flat kernel: 257 ends in a partial 256-thread block
// and holds every special pair, 256 is exactly one block, 2x3x4x5 is a 4-D
// equal shape, and the last one is a large tensor. The others take the 4-D
// broadcast kernel: a scalar on either side, one broadcast axis, the last
// axis only, axes broadcast on both sides at once, and a large tensor.
const ShapeCase kShapes[] = {
    {{{1, 1, 1, 257}}, {{1, 1, 1, 257}}, 1},
    {{{1, 1, 1, 70001}}, {{1, 1, 1, 70001}}, 1},
    {{{2, 3, 4, 5}}, {{2, 3, 4, 5}}, 1},
    {{{2, 3, 4, 5}}, {{1, 1, 1, 1}}, 1},
    {{{1, 1, 1, 1}}, {{2, 3, 4, 5}}, 1},
    {{{2, 64, 7, 9}}, {{1, 64, 1, 1}}, 1},
    {{{1, 4, 33, 65}}, {{1, 1, 1, 65}}, 1},
    {{{2, 1, 6, 1}}, {{1, 5, 1, 7}}, 1},
    {{{1, 1, 1, 256}}, {{1, 1, 1, 256}}, 2},
    {{{1, 1, 1, 1048579}}, {{1, 1, 1, 1048579}}, 3},
    {{{4, 64, 64, 64}}, {{1, 64, 1, 64}}, 3},
};

// {input, output} of the hip_expand cases: a scalar, a per-channel vector and
// two broadcast axes.
const Shape4 kExpandShapes[][2] = {
    {{{1, 1, 1, 1}}, {{1, 1, 1, 257}}},
    {{{1, 3, 1, 1}}, {{2, 3, 11, 13}}},
    {{{2, 1, 6, 1}}, {{2, 5, 6, 7}}},
};

struct Options {
  int coverage = 3;
  bool custom = false;
  Shape4 lhs{{2, 3, 4, 5}};
  Shape4 rhs{{1, 3, 1, 1}};
  int op = 0;
  uint64_t seed = 0;
  bool seed_set = false;
};

constexpr int64_t kMaxVolume = int64_t{1} << 28;

// True when the volume is at most kMaxVolume. Checks before each multiply so
// extents whose product exceeds int64_t are rejected instead of overflowing.
bool volume_in_range(const Shape4& s) {
  int64_t v = 1;
  for (int64_t extent : s.d) {
    if (extent > kMaxVolume / v) {
      return false;
    }
    v *= extent;
  }
  return true;
}

// "NxCxHxW", each extent in [1, 2^20] and the volume at most 2^28.
Shape4 parse_shape(const std::string& text, const char* name) {
  Shape4 s{};
  size_t start = 0;
  for (int i = 0; i < 4; ++i) {
    const size_t x = text.find('x', start);
    if ((i < 3) == (x == std::string::npos)) {
      throw std::invalid_argument(std::string(name) + " must be NxCxHxW");
    }
    s.d[i] = hipdnn_ep_test::input::integer(
        text.substr(start, i < 3 ? x - start : std::string::npos), name, 1,
        int64_t{1} << 20);
    start = x + 1;
  }
  if (!volume_in_range(s)) {
    throw std::invalid_argument(std::string(name) + " volume is too large");
  }
  return s;
}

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
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument == "--coverage") {
      o.coverage = static_cast<int>(integer(value(argc, argv, i), "coverage", 1, 3));
    } else if (argument == "--lhs") {
      o.lhs = parse_shape(value(argc, argv, i), "lhs");
      o.custom = true;
    } else if (argument == "--rhs") {
      o.rhs = parse_shape(value(argc, argv, i), "rhs");
      o.custom = true;
    } else if (argument == "--op") {
      const std::string name = value(argc, argv, i);
      o.op = -1;
      for (int k = 0; k < kOpCount; ++k) {
        if (name == kOpNames[k]) {
          o.op = k;
        }
      }
      if (o.op < 0) {
        throw std::invalid_argument("op must be add, mul, min, max or div");
      }
      o.custom = true;
    } else if (argument == "--seed") {
      o.seed = static_cast<uint64_t>(integer(value(argc, argv, i), "seed", 0));
      o.seed_set = true;
      o.custom = true;
    } else {
      throw std::invalid_argument(
          "unknown argument " + argument +
          "; usage: [--coverage 1|2|3] | [--lhs NxCxHxW] [--rhs NxCxHxW] "
          "[--op add|mul|min|max|div] [--seed <seed>]");
    }
  }
  const Shape4 out = broadcast_shape(o.lhs, o.rhs);
  if (!volume_in_range(out)) {
    throw std::invalid_argument("output volume is too large");
  }
  if (!o.seed_set) {
    o.seed = static_cast<uint64_t>(out.volume());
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
    std::cout << "elementwise_binary custom case: op=" << kOpNames[options.op]
              << " lhs=" << options.lhs.text() << " rhs=" << options.rhs.text()
              << " seed=" << options.seed << '\n';
    all_pass = run_case(options.op, options.lhs, options.rhs, options.seed,
                        !options.seed_set, stream);
  } else {
    int shape_count = 0;
    for (const ShapeCase& s : kShapes) {
      shape_count += s.min_coverage <= options.coverage ? 1 : 0;
    }
    std::cout << "elementwise_binary coverage=" << options.coverage
              << " -> running " << shape_count << " shape(s) x " << kOpCount
              << " op(s) (add, mul, min, max, div) + "
              << std::size(kExpandShapes) << " hip_expand + 1 unsupported = "
              << shape_count * kOpCount + std::size(kExpandShapes) + 1
              << " elementwise_binary cases\n";
    for (const ShapeCase& s : kShapes) {
      if (s.min_coverage > options.coverage) {
        continue;
      }
      const uint64_t seed =
          static_cast<uint64_t>(broadcast_shape(s.lhs, s.rhs).volume());
      for (int op = 0; op < kOpCount; ++op) {
        all_pass = run_case(op, s.lhs, s.rhs, seed, true, stream) && all_pass;
      }
    }
    for (const auto& shapes : kExpandShapes) {
      all_pass = run_expand_case(shapes[0], shapes[1], stream) && all_pass;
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
