/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * Standalone unit test for hip_rope_forward, half-rotated (interleaved = 0),
 * with fp16 input, cos/sin tables and output.
 *
 * Every output is compared with a CPU reference computed in fp32 from the
 * fp16 inputs: a rotated pair (x0, x1) becomes x0 * c - x1 * s and
 * x0 * s + x1 * c. The kernel computes in fp16, so a rotated value may differ
 * by a few fp16 ulps; a column past rotary_dim must be copied bit for bit.
 *
 * Table forms (how a token (b, s) finds its cos/sin row):
 *   token    no position_ids, batch * seq rows: row b * seq + s
 *   position no position_ids, seq rows shared by every batch: row s
 *   shared   no position_ids, one row for every token
 *   ids      position_ids [batch, seq] into a 37-row table, some out of range
 *            (clamped to the table)
 * The first three are a per-token cos/sin table and its broadcasts over
 * batch and over batch and sequence.
 *
 * Each case runs twice with two different fill bytes in the output buffer,
 * which has guard elements on both sides: an element the kernel did not write
 * or a write outside the output fails at least one of the two runs. A case
 * that passes is then timed with the shared UT timer
 * (common/hip_adaptive_timing.h).
 *
 * Usage:
 *   test_rope.exe [--coverage 1|2|3]     built-in cases (default 3)
 *   test_rope.exe --batch <b> --seq <s> --heads <h> --head-dim <d>
 *                 [--rotary-dim <r>] [--layout bsnh|bnsh]
 *                 [--table token|position|shared|ids] [--seed <seed>]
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
// The timed launches rotate over copies of the input and the tables, so that
// each launch reads them from DRAM as in a model rather than from L2 / the
// Infinity Cache; each copy is read again only after kColdRotationBytes of
// other copies. HIPDNN_KERNEL_UT_WARM=1 times one copy back to back instead.
// Same scheme as the other leaves (e.g. div/Xbf16_Wbf16_Ybf16).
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

// Mean time of one complete hip_rope_forward call; launch(c) uses input
// copy c. The shared UT policy selects the call count.
template <class Launch>
double rotatedMeanMs(hipStream_t stream, const ColdCopies& copies,
                     Launch&& launch) {
  return timing::adaptiveRotatedMeanMs(
      stream, copies, launch, holdReleaseFlag(),
      [&](const int* flag) { holdStreamKernel<<<1, 1, 0, stream>>>(flag); },
      warmTiming(), kColdSettleBytes, "rope_xfp16_wfp16_yfp16",
      "hip_rope_forward");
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
constexpr int64_t kIdsTableRows = 37;

enum class Table { Token, Position, Shared, Ids };

const char* table_name(Table t) {
  switch (t) {
  case Table::Token:
    return "token";
  case Table::Position:
    return "position";
  case Table::Shared:
    return "shared";
  case Table::Ids:
    return "ids";
  }
  return "?";
}

struct Case {
  bool bnsh;
  Table table;
  int64_t batch, seq, heads, head_dim, rotary_dim;
  int min_coverage;
};

uint64_t next_random(uint64_t* state) {
  *state ^= *state << 13;
  *state ^= *state >> 7;
  *state ^= *state << 17;
  return *state;
}

// A value in [-1, 1) on a 1/4096 grid, exact in fp16.
float random_unit(uint64_t* state) {
  return static_cast<float>(static_cast<int64_t>(next_random(state) % 8192) -
                            4096) /
         4096.0f;
}

std::vector<__half> random_halves(size_t n, uint64_t* state) {
  std::vector<__half> v(n);
  for (__half& h : v) {
    h = __float2half(random_unit(state));
  }
  return v;
}

int64_t table_rows(const Case& c) {
  switch (c.table) {
  case Table::Token:
    return c.batch * c.seq;
  case Table::Position:
    return c.seq;
  case Table::Shared:
    return 1;
  case Table::Ids:
    return kIdsTableRows;
  }
  return 0;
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
                 env_or("HIPDNN_RESULTS_OP", "rope"),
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
    row.config = "fixed:rope";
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

// ---- reference -------------------------------------------------------------

int64_t element_offset(const Case& c, int64_t b, int64_t s, int64_t h,
                       int64_t d) {
  if (c.bnsh) {
    return ((b * c.heads + h) * c.seq + s) * c.head_dim + d;
  }
  return ((b * c.seq + s) * c.heads + h) * c.head_dim + d;
}

int64_t reference_row(const Case& c, const std::vector<int64_t>& ids,
                      int64_t b, int64_t s) {
  switch (c.table) {
  case Table::Token:
    return b * c.seq + s;
  case Table::Position:
    return s;
  case Table::Shared:
    return 0;
  case Table::Ids:
    return std::clamp<int64_t>(ids[b * c.seq + s], 0, kIdsTableRows - 1);
  }
  return 0;
}

// fp32 rotation of the fp16 inputs; columns past rotary_dim copy the input.
std::vector<float> reference(const Case& c, const std::vector<__half>& x,
                             const std::vector<__half>& cos,
                             const std::vector<__half>& sin,
                             const std::vector<int64_t>& ids) {
  const int64_t half = c.rotary_dim / 2;
  std::vector<float> out(x.size());
  for (int64_t b = 0; b < c.batch; ++b)
    for (int64_t s = 0; s < c.seq; ++s) {
      const int64_t row = reference_row(c, ids, b, s);
      for (int64_t h = 0; h < c.heads; ++h)
        for (int64_t d = 0; d < c.head_dim; ++d) {
          const int64_t i = element_offset(c, b, s, h, d);
          if (d >= c.rotary_dim) {
            out[i] = __half2float(x[i]);
            continue;
          }
          const int64_t p = d % half;
          const float x0 = __half2float(x[element_offset(c, b, s, h, p)]);
          const float x1 =
              __half2float(x[element_offset(c, b, s, h, p + half)]);
          const float cv = __half2float(cos[row * half + p]);
          const float sv = __half2float(sin[row * half + p]);
          out[i] = d < half ? x0 * cv - x1 * sv : x0 * sv + x1 * cv;
        }
    }
  return out;
}

// ---- cases -----------------------------------------------------------------

std::string case_name(const Case& c, uint64_t seed) {
  std::string name = std::string(c.bnsh ? "bnsh" : "bsnh") + "_" +
                     table_name(c.table) + "_B" + std::to_string(c.batch) +
                     "_S" + std::to_string(c.seq) + "_H" +
                     std::to_string(c.heads) + "_D" +
                     std::to_string(c.head_dim) + "_R" +
                     std::to_string(c.rotary_dim);
  if (seed != 0) {
    name += "_seed" + std::to_string(seed);
  }
  return name;
}

// A rotated value may be a few fp16 ulps off the fp32 reference (the kernel
// rounds each product and the sum); a copied column must be exact.
bool run_rope_case(const Case& c, uint64_t seed, hipStream_t stream) {
  const std::string name = case_name(c, seed);
  hipdnn_ep_test::timing::CaseScope timing_case("rope/Xfp16_Wfp16_Yfp16", name,
                                                "hip_rope_forward");
  ResultRow result(name);
  const int64_t rows = table_rows(c);
  const int64_t half = c.rotary_dim / 2;
  const uint64_t count = static_cast<uint64_t>(c.batch * c.seq * c.heads *
                                               c.head_dim);
  const size_t x_bytes = hipdnn_ep_test::input::bytes({count}, sizeof(__half));
  const size_t table_bytes = hipdnn_ep_test::input::bytes(
      {static_cast<uint64_t>(rows), static_cast<uint64_t>(half)},
      sizeof(__half));

  uint64_t state = (seed + 1) * 0x9E3779B97F4A7C15ull;
  const std::vector<__half> x = random_halves(count, &state);
  const std::vector<__half> cos = random_halves(rows * half, &state);
  const std::vector<__half> sin = random_halves(rows * half, &state);
  std::vector<int64_t> ids;
  if (c.table == Table::Ids) {
    ids.resize(c.batch * c.seq);
    for (int64_t& id : ids) {
      id = static_cast<int64_t>(next_random(&state) % (kIdsTableRows + 6)) - 3;
    }
  }
  const std::vector<float> want = reference(c, x, cos, sin, ids);

  DeviceBytes d_x(x_bytes);
  DeviceBytes d_cos(table_bytes);
  DeviceBytes d_sin(table_bytes);
  DeviceBytes d_ids(std::max<size_t>(ids.size() * sizeof(int64_t), 1));
  upload(d_x.get(), x.data(), x_bytes);
  upload(d_cos.get(), cos.data(), table_bytes);
  upload(d_sin.get(), sin.data(), table_bytes);
  if (!ids.empty()) {
    upload(d_ids.get(), ids.data(), ids.size() * sizeof(int64_t));
  }
  const void* pos = ids.empty() ? nullptr : d_ids.get();
  const size_t guard_bytes = kGuardElements * sizeof(__half);
  const size_t out_bytes = x_bytes + 2 * guard_bytes;
  DeviceBytes d_out(out_bytes);
  auto launch = [&](const void* in, const void* cs, const void* sn) {
    return hip_rope_forward(reinterpret_cast<void*>(stream), in, pos, cs, sn,
                            d_out.get() + guard_bytes, c.batch, c.seq, c.heads,
                            c.head_dim, c.rotary_dim, rows,
                            /*interleaved=*/0, sizeof(__half), c.bnsh ? 1 : 0);
  };

  bool pass = true;
  double ssd = 0.0, ssr = 0.0;
  for (uint8_t fill : kFillBytes) {
    const std::vector<uint8_t> filled(out_bytes, fill);
    upload(d_out.get(), filled.data(), out_bytes);
    const int status = launch(d_x.get(), d_cos.get(), d_sin.get());
    if (status != 0) {
      std::cout << "FAIL " << name << " hip_rope_forward returned " << status
                << '\n';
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
    ssd = ssr = 0.0;
    for (uint64_t i = 0; i < count; ++i) {
      __half got_h;
      std::memcpy(&got_h, out.data() + guard_bytes + i * sizeof(__half),
                  sizeof(got_h));
      const float got = __half2float(got_h);
      const int64_t d = static_cast<int64_t>(i % c.head_dim);
      const bool copied = d >= c.rotary_dim;
      const float diff = std::fabs(got - want[i]);
      const bool ok = copied ? got == want[i]
                             : std::isfinite(got) &&
                                   diff <= 3e-3f + 2e-3f * std::fabs(want[i]);
      ssd += static_cast<double>(diff) * diff;
      ssr += static_cast<double>(want[i]) * want[i];
      if (!ok) {
        if (first < 0) {
          first = static_cast<int64_t>(i);
        }
        ++mismatches;
      }
    }
    const bool ok = guards_ok && mismatches == 0;
    if (!ok) {
      std::printf("FAIL %s fill=0x%02x mismatches=%lld guards=%s", name.c_str(),
                  fill, static_cast<long long>(mismatches),
                  guards_ok ? "PASS" : "FAIL");
      if (first >= 0) {
        __half got_h;
        std::memcpy(&got_h, out.data() + guard_bytes + first * sizeof(__half),
                    sizeof(got_h));
        std::printf(" first=%lld got=%g want=%g",
                    static_cast<long long>(first), __half2float(got_h),
                    want[first]);
      }
      std::printf("\n");
    }
    pass = pass && ok;
  }
  const double rel_l2 = ssr > 0.0 ? std::sqrt(ssd / ssr) : std::sqrt(ssd);

  double time_ms = 0.0;
  if (pass) {
    const hipdnn_ep_test::ColdCopies inputs({{d_x.get(), x_bytes},
                                             {d_cos.get(), table_bytes},
                                             {d_sin.get(), table_bytes}});
    time_ms = hipdnn_ep_test::rotatedMeanMs(stream, inputs, [&](int k) {
      return launch(inputs.part(k, 0), inputs.part(k, 1), inputs.part(k, 2));
    });
    std::printf("PASS %s relL2=%.3e time_ms=%.6f\n", name.c_str(), rel_l2,
                time_ms);
  }
  result.finish(pass, rel_l2, time_ms);
  return pass;
}

// Without position_ids a row count other than 1, seq or batch * seq has no
// row for some tokens: the entry must refuse it (non-zero) and leave the
// output untouched. Not timed.
bool run_rejected_rows_case(hipStream_t stream) {
  const int64_t batch = 2, seq = 5, heads = 2, head_dim = 64, rows = 3;
  const std::string name = "rejected_rows3_B2_S5";
  hipdnn_ep_test::timing::CaseScope timing_case("rope/Xfp16_Wfp16_Yfp16", name,
                                                "hip_rope_forward");
  ResultRow result(name);
  const size_t x_bytes = static_cast<size_t>(batch * seq * heads * head_dim) * sizeof(__half);
  const size_t table_bytes = static_cast<size_t>(rows * head_dim / 2) * sizeof(__half);
  DeviceBytes d_x(x_bytes), d_cos(table_bytes), d_sin(table_bytes), d_out(x_bytes);
  HIP_CHECK(hipMemset(d_x.get(), 0, x_bytes));
  HIP_CHECK(hipMemset(d_cos.get(), 0, table_bytes));
  HIP_CHECK(hipMemset(d_sin.get(), 0, table_bytes));
  const std::vector<uint8_t> filled(x_bytes, kFillBytes[0]);
  upload(d_out.get(), filled.data(), x_bytes);
  const int status = hip_rope_forward(reinterpret_cast<void*>(stream), d_x.get(), nullptr,
                                      d_cos.get(), d_sin.get(), d_out.get(), batch, seq, heads,
                                      head_dim, head_dim, rows, /*interleaved=*/0,
                                      sizeof(__half), /*is_bnsh=*/0);
  HIP_CHECK(hipStreamSynchronize(stream));
  const bool untouched = download(d_out.get(), x_bytes) == filled;
  const bool pass = status != 0 && untouched;
  std::cout << (pass ? "PASS " : "FAIL ") << name << " status=" << status
            << " output_untouched=" << (untouched ? "yes" : "no")
            << " (a 'cos/sin rows' message above is expected)\n";
  result.finish(pass, pass ? 0.0 : 1.0, 0.0);
  return pass;
}

// Tier 1 reaches every table form in both layouts; tier 2 adds partial
// rotation, a one-token decode and a batch of one; tier 3 adds prefill-sized
// token-major rows.
constexpr Case kCases[] = {
    {false, Table::Token, 2, 5, 4, 64, 64, 1},
    {false, Table::Position, 3, 7, 2, 128, 128, 1},
    {false, Table::Shared, 2, 9, 4, 64, 64, 1},
    {false, Table::Ids, 2, 6, 4, 64, 64, 1},
    {true, Table::Token, 2, 5, 4, 64, 64, 1},
    {true, Table::Position, 3, 6, 2, 64, 64, 1},
    {true, Table::Shared, 2, 3, 4, 64, 64, 1},
    {false, Table::Position, 2, 8, 4, 64, 32, 2},
    {true, Table::Token, 2, 4, 2, 128, 64, 2},
    {false, Table::Token, 1, 1, 32, 128, 128, 2},
    {false, Table::Shared, 1, 7, 2, 128, 128, 2},
    {false, Table::Token, 1, 256, 32, 128, 128, 3},
    {false, Table::Position, 4, 64, 8, 128, 128, 3},
};

struct Options {
  int coverage = 3;
  bool custom = false;
  Case c{false, Table::Token, 1, 7, 32, 128, 0, 1};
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
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument == "--coverage") {
      o.coverage =
          static_cast<int>(integer(value(argc, argv, i), "coverage", 1, 3));
      continue;
    }
    o.custom = true;
    if (argument == "--batch") {
      o.c.batch = integer(value(argc, argv, i), "batch", 1, 4096);
    } else if (argument == "--seq") {
      o.c.seq = integer(value(argc, argv, i), "seq", 1, 1 << 16);
    } else if (argument == "--heads") {
      o.c.heads = integer(value(argc, argv, i), "heads", 1, 256);
    } else if (argument == "--head-dim") {
      o.c.head_dim = integer(value(argc, argv, i), "head-dim", 2, 1024);
    } else if (argument == "--rotary-dim") {
      o.c.rotary_dim = integer(value(argc, argv, i), "rotary-dim", 2, 1024);
    } else if (argument == "--seed") {
      o.seed = static_cast<uint64_t>(integer(value(argc, argv, i), "seed", 0));
    } else if (argument == "--layout") {
      const std::string v = value(argc, argv, i);
      if (v != "bsnh" && v != "bnsh") {
        throw std::invalid_argument("layout must be bsnh or bnsh");
      }
      o.c.bnsh = v == "bnsh";
    } else if (argument == "--table") {
      const std::string v = value(argc, argv, i);
      if (v == "token") {
        o.c.table = Table::Token;
      } else if (v == "position") {
        o.c.table = Table::Position;
      } else if (v == "shared") {
        o.c.table = Table::Shared;
      } else if (v == "ids") {
        o.c.table = Table::Ids;
      } else {
        throw std::invalid_argument(
            "table must be token, position, shared or ids");
      }
    } else {
      throw std::invalid_argument(
          "unknown argument " + argument +
          "; usage: [--coverage 1|2|3] | [--batch <b>] [--seq <s>] "
          "[--heads <h>] [--head-dim <d>] [--rotary-dim <r>] "
          "[--layout bsnh|bnsh] [--table token|position|shared|ids] "
          "[--seed <seed>]");
    }
  }
  if (o.c.rotary_dim == 0) {
    o.c.rotary_dim = o.c.head_dim;
  }
  if (o.c.rotary_dim % 2 != 0 || o.c.rotary_dim > o.c.head_dim) {
    throw std::invalid_argument(
        "rotary-dim must be even and at most head-dim");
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
    std::cout << "rope custom case: " << case_name(options.c, options.seed)
              << '\n';
    all_pass = run_rope_case(options.c, options.seed, stream);
  } else {
    int case_count = 0;
    for (const Case& c : kCases) {
      case_count += c.min_coverage <= options.coverage ? 1 : 0;
    }
    std::cout << "rope coverage=" << options.coverage << " -> running "
              << case_count << " case(s) + 1 rejected row count\n";
    for (const Case& c : kCases) {
      if (c.min_coverage > options.coverage) {
        continue;
      }
      all_pass = run_rope_case(c, 0, stream) && all_pass;
    }
    all_pass = run_rejected_rows_case(stream) && all_pass;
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
