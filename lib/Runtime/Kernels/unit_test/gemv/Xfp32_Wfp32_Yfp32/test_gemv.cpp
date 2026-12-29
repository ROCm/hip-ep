/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Standalone unit test for hip_gemv_f32_kn: out[N] = a[K] . B[K, N] with fp32
 * operands, B row-major (N contiguous) and fp32 accumulation, the GEMV that
 * MatMul uses for a one-row product with a narrow constant weight (an MoE
 * router).
 *
 * Every output is compared with a double CPU reference computed in this file
 * from the same fp32 inputs: the relative L2 error must stay within
 * 1e-5 and no output may be NaN or inf.
 *
 * The kernel gives each workgroup one 16-byte vector of columns (4
 * elements), or two vectors when N / 4 >= 64, and walks K in steps of 2048
 * rows (one vector) or 1024 rows (two vectors). The shapes cover both
 * layouts, a K that is a multiple of the step and one that ends in a partial
 * step for each, an odd vector count with two vectors (the last workgroup
 * has one), a K below one step's row groups, the largest K and N the MatMul
 * dispatch sends here, and the router shapes it serves.
 *
 * Each case runs twice with two different fill bytes in the output buffer,
 * which has guard elements on both sides: an element the kernel did not write
 * or a write outside the output fails at least one of the two runs. A case
 * that passes is then timed with the shared UT timer
 * (common/hip_adaptive_timing.h). Arguments the launcher rejects (N not a
 * multiple of 4, B not 16-byte aligned, K = 0) must return -1 and leave
 * the output untouched.
 *
 * Usage:
 *   test_gemv.exe [--coverage 1|2|3]     built-in shapes (default 3)
 *   test_gemv.exe --k <K> --n <N> [--seed <seed>]
 *                                        one case of that shape; seed
 *                                        defaults to K * 65536 + N
 */

#include "hip_custom_kernels.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "../../common/hip_adaptive_timing.h"
#include "../../common/ut_case_input.h"

#include <algorithm>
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
// The timed launches rotate over copies of the inputs, so that each launch
// reads its weights from DRAM as in a model rather than from L2 / the Infinity
// Cache; each copy is read again only after kColdRotationBytes of other
// copies. HIPDNN_KERNEL_UT_WARM=1 times one copy back to back instead. Same
// scheme as the other leaves (e.g. cast/Xfp32_Yfp64).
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

// Mean time of one complete hip_gemv_f32_kn call; launch(c) uses input copy c. The
// shared UT policy selects the call count.
template <class Launch>
double rotatedMeanMs(hipStream_t stream, const ColdCopies& copies,
                     Launch&& launch) {
  return timing::adaptiveRotatedMeanMs(
      stream, copies, launch, holdReleaseFlag(),
      [&](const int* flag) { holdStreamKernel<<<1, 1, 0, stream>>>(flag); },
      warmTiming(), kColdSettleBytes, "gemv_xfp32_wfp32_yfp32", "hip_gemv_f32_kn");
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

constexpr const char* kLeaf = "gemv/Xfp32_Wfp32_Yfp32";
using Elem = float;
// Elements of one 16-byte vector; N must be a multiple of it.
constexpr int64_t kVec = 4;
// Relative L2 error bound against the double reference.
constexpr double kTolerance = 1e-5;
constexpr int64_t kGuardElements = 64;
constexpr uint8_t kFillBytes[2] = {0xa5, 0x5a};

int launch_gemv(hipStream_t stream, const void* a, const void* b, void* out,
                int64_t k, int64_t n) {
  return hip_gemv_f32_kn(reinterpret_cast<void*>(stream), a, b, out, k, n);
}

float to_float(Elem x) { return static_cast<float>(x); }
Elem from_float(float x) { return static_cast<Elem>(x); }

uint64_t next_random(uint64_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 7;
  *state ^= *state << 17;
  return *state;
}

// Uniform in [-1, 1).
float uniform(uint64_t* state) {
  return static_cast<float>(next_random(state) >> 40) * (2.0f / 16777216.0f) -
         1.0f;
}

// ---- inputs and reference ----------------------------------------------------

struct Operands {
  std::vector<Elem> a, b;
  std::vector<double> want;
};

// a uniform in [-1, 1), B uniform in [-1, 1) / sqrt(K) so that outputs stay
// near 1 at every K. The reference sums the rounded inputs in double.
Operands make_operands(int64_t k, int64_t n, uint64_t seed) {
  Operands o;
  uint64_t state = seed * 0x9E3779B97F4A7C15ull + 1;
  const float b_scale = 1.0f / std::sqrt(static_cast<float>(k));
  o.a.resize(static_cast<size_t>(k));
  o.b.resize(static_cast<size_t>(k * n));
  for (Elem& x : o.a) {
    x = from_float(uniform(&state));
  }
  for (Elem& x : o.b) {
    x = from_float(uniform(&state) * b_scale);
  }
  o.want.assign(static_cast<size_t>(n), 0.0);
  for (int64_t r = 0; r < k; ++r) {
    const double av = to_float(o.a[static_cast<size_t>(r)]);
    const Elem* row = o.b.data() + r * n;
    for (int64_t c = 0; c < n; ++c) {
      o.want[static_cast<size_t>(c)] += av * to_float(row[c]);
    }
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
                 env_or("HIPDNN_RESULTS_OP", "gemv"),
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
// case returning early still reports FAIL. finish() binds a timed PASS to its
// UT_TIMING record, so the case's timing::CaseScope must be alive when it is
// called.
struct ResultRow {
  CsvRow row;
  explicit ResultRow(std::string shape) {
    row.shape = std::move(shape);
    row.config = "fixed:gemv_kn";
    row.rel_l2 = 1.0;
    row.verdict = "FAIL";
  }
  ResultRow(const ResultRow&) = delete;
  ResultRow& operator=(const ResultRow&) = delete;
  ~ResultRow() { CsvWriter().write(row); }
  void finish(bool pass, double rel_l2, double time_ms) {
    row.rel_l2 = rel_l2;
    row.verdict = pass ? "PASS" : "FAIL";
    row.time_ms = time_ms;
    hipdnn_ep_test::timing::emitCsvBinding(row.shape, row.config, row.verdict,
                                           row.rel_l2, row.time_ms);
  }
};

// ---- cases -----------------------------------------------------------------

// Every output within kTolerance (relative L2) of the reference, all finite,
// and nothing outside the output written, for both fill bytes. A passing case
// is then timed.
bool run_gemv_case(int64_t k, int64_t n, uint64_t seed, const char* note,
                   hipStream_t stream) {
  std::string name = "k" + std::to_string(k) + "_n" + std::to_string(n);
  if (seed != static_cast<uint64_t>(k * 65536 + n)) {
    name += "_seed" + std::to_string(seed);
  }
  hipdnn_ep_test::timing::CaseScope timing_case(kLeaf, name, "hip_gemv_f32_kn");
  ResultRow result(name);
  const Operands o = make_operands(k, n, seed);
  const size_t a_bytes = hipdnn_ep_test::input::bytes(
      {static_cast<uint64_t>(k)}, sizeof(Elem));
  const size_t b_bytes = hipdnn_ep_test::input::bytes(
      {static_cast<uint64_t>(k), static_cast<uint64_t>(n)}, sizeof(Elem));
  DeviceBytes d_a(a_bytes), d_b(b_bytes);
  upload(d_a.get(), o.a.data(), a_bytes);
  upload(d_b.get(), o.b.data(), b_bytes);
  const size_t guard_bytes = kGuardElements * sizeof(Elem);
  const size_t data_bytes = static_cast<size_t>(n) * sizeof(Elem);
  const size_t out_bytes = data_bytes + 2 * guard_bytes;
  DeviceBytes d_out(out_bytes);

  bool pass = true;
  double worst_rel_l2 = 0.0;
  for (uint8_t fill : kFillBytes) {
    const std::vector<uint8_t> filled(out_bytes, fill);
    upload(d_out.get(), filled.data(), out_bytes);
    const int status = launch_gemv(stream, d_a.get(), d_b.get(),
                                   d_out.get() + guard_bytes, k, n);
    if (status != 0) {
      std::cout << "FAIL " << name << " hip_gemv_f32_kn returned " << status << '\n';
      return false;
    }
    HIP_CHECK(hipStreamSynchronize(stream));
    const std::vector<uint8_t> out = download(d_out.get(), out_bytes);

    bool guards_ok = true;
    for (size_t b = 0; b < guard_bytes; ++b) {
      guards_ok = guards_ok && out[b] == fill &&
                  out[out_bytes - guard_bytes + b] == fill;
    }
    std::vector<Elem> got(static_cast<size_t>(n));
    std::memcpy(got.data(), out.data() + guard_bytes, data_bytes);
    double err2 = 0.0, ref2 = 0.0;
    int64_t non_finite = 0;
    for (int64_t c = 0; c < n; ++c) {
      const double g = to_float(got[static_cast<size_t>(c)]);
      const double w = o.want[static_cast<size_t>(c)];
      if (!std::isfinite(g)) {
        ++non_finite;
        continue;
      }
      err2 += (g - w) * (g - w);
      ref2 += w * w;
    }
    const double rel_l2 = std::sqrt(err2 / std::max(ref2, 1e-30));
    worst_rel_l2 = std::max(worst_rel_l2, rel_l2);
    const bool ok = guards_ok && non_finite == 0 && rel_l2 <= kTolerance;
    if (!ok) {
      std::printf("FAIL %s fill=0x%02x relL2=%.3e non_finite=%lld guards=%s\n",
                  name.c_str(), fill, rel_l2, static_cast<long long>(non_finite),
                  guards_ok ? "PASS" : "FAIL");
    }
    pass = pass && ok;
  }

  double time_ms = 0.0;
  if (pass) {
    const hipdnn_ep_test::ColdCopies inputs(
        {{d_a.get(), a_bytes}, {d_b.get(), b_bytes}});
    time_ms = hipdnn_ep_test::rotatedMeanMs(stream, inputs, [&](int c) {
      return launch_gemv(stream, inputs.part(c, 0), inputs.part(c, 1),
                         d_out.get() + guard_bytes, k, n);
    });
    std::printf("PASS %s relL2=%.3e time_ms=%.6f (%s)\n", name.c_str(),
                worst_rel_l2, time_ms, note);
  }
  result.finish(pass, worst_rel_l2, time_ms);
  return pass;
}

// Arguments the launcher rejects. Not timed.
struct Rejected {
  const char* name;
  int64_t k, n;
  // Bytes added to B's address (a multiple of 16 is aligned).
  size_t b_offset;
};

constexpr Rejected kRejected[] = {
    {"unsupported_n_not_a_vector_multiple", 2048, 258, 0},
    {"unsupported_b_misaligned", 2048, 256, sizeof(Elem)},
    {"unsupported_k_zero", 0, 256, 0},
};

// The launcher must return -1 and leave the output untouched.
bool run_rejected_case(const Rejected& r, hipStream_t stream) {
  hipdnn_ep_test::timing::CaseScope timing_case(kLeaf, r.name, "hip_gemv_f32_kn");
  ResultRow result(r.name);
  const size_t k_rows = static_cast<size_t>(std::max<int64_t>(r.k, 1));
  const size_t b_bytes = k_rows * static_cast<size_t>(r.n) * sizeof(Elem);
  DeviceBytes d_a(k_rows * sizeof(Elem)), d_b(b_bytes + 16);
  HIP_CHECK(hipMemset(d_a.get(), 0, k_rows * sizeof(Elem)));
  HIP_CHECK(hipMemset(d_b.get(), 0, b_bytes + 16));
  const size_t out_bytes = static_cast<size_t>(r.n) * sizeof(Elem);
  DeviceBytes d_out(out_bytes);
  const std::vector<uint8_t> filled(out_bytes, kFillBytes[0]);
  upload(d_out.get(), filled.data(), filled.size());
  const int status = launch_gemv(stream, d_a.get(), d_b.get() + r.b_offset,
                                 d_out.get(), r.k, r.n);
  HIP_CHECK(hipStreamSynchronize(stream));
  const bool untouched = download(d_out.get(), out_bytes) == filled;
  const bool pass = status == -1 && untouched;
  std::cout << (pass ? "PASS " : "FAIL ") << r.name << " status=" << status
            << " output_untouched=" << (untouched ? "yes" : "no")
            << " (an 'unsupported' message above is expected)\n";
  result.finish(pass, pass ? 0.0 : 1.0, 0.0);
  return pass;
}

struct Shape {
  int64_t k, n;
  int min_coverage;
  const char* note;
};

// One vector per workgroup below N = 64 * kVec, two from there; steps of 2048
// and 1024 rows respectively.
constexpr Shape kShapes[] = {
    {4096, 128, 1, "Mistral-Small-4 router, one vector per workgroup"},
    {2048, 256, 1, "Laguna-XS router, two vectors per workgroup"},
    {1000, 256, 1, "two vectors, K ends in a partial step"},
    {2880, 128, 2, "one vector, K ends in a partial step"},
    {3072, 256, 2, "Laguna-S router"},
    {4096, 288, 2, "Step-3.5-Flash router"},
    {2048, 64, 2, "GLM-4.7-Flash router, 16 workgroups"},
    {2048, 260, 2, "two vectors, odd vector count: the last workgroup has one"},
    {520, 4, 3, "one workgroup, K below one step"},
    {16, 8, 3, "K below the row groups of one step"},
    {8192, 512, 3, "the MatMul dispatch's largest K and N"},
};

struct Options {
  int coverage = 3;
  bool custom = false;
  int64_t k = 2048;
  int64_t n = 256;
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
    } else if (argument == "--k") {
      o.k = integer(value(argc, argv, i), "k", 1, 65536);
      o.custom = true;
    } else if (argument == "--n") {
      o.n = integer(value(argc, argv, i), "n", 1, 65536);
      o.custom = true;
    } else if (argument == "--seed") {
      o.seed = static_cast<uint64_t>(integer(value(argc, argv, i), "seed", 0));
      seed_set = true;
      o.custom = true;
    } else {
      throw std::invalid_argument(
          "unknown argument " + argument +
          "; usage: [--coverage 1|2|3] | [--k <K>] [--n <N>] [--seed <seed>]");
    }
  }
  if (o.n % kVec != 0) {
    throw std::invalid_argument("n must be a multiple of " +
                                std::to_string(kVec));
  }
  if (!seed_set) {
    o.seed = static_cast<uint64_t>(o.k * 65536 + o.n);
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
    std::cout << "gemv custom case: k=" << options.k << " n=" << options.n
              << " seed=" << options.seed << '\n';
    all_pass = run_gemv_case(options.k, options.n, options.seed, "custom",
                             stream);
  } else {
    int shape_count = 0;
    for (const Shape& s : kShapes) {
      shape_count += s.min_coverage <= options.coverage ? 1 : 0;
    }
    const int rejected =
        static_cast<int>(sizeof(kRejected) / sizeof(kRejected[0]));
    std::cout << "gemv coverage=" << options.coverage << " -> running "
              << shape_count << " shape(s) + " << rejected
              << " rejected-argument cases = " << shape_count + rejected
              << " gemv cases\n";
    for (const Shape& s : kShapes) {
      if (s.min_coverage > options.coverage) {
        continue;
      }
      all_pass = run_gemv_case(s.k, s.n, static_cast<uint64_t>(s.k * 65536 + s.n),
                               s.note, stream) &&
                 all_pass;
    }
    for (const Rejected& r : kRejected) {
      all_pass = run_rejected_case(r, stream) && all_pass;
    }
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
