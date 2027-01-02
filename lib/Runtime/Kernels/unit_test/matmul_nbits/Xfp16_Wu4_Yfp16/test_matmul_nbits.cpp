/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * custom_kernels MatMulNBits bits=4 (uint4, nibble-packed) Verification.
 *
 * Unit-test model: inputs and the CPU reference are generated in-process
 * (no python or on-disk data; timing uses unit_test/common/) -- inputs, the uint4 packing, and the
 * dequant+matmul CPU reference are all generated in-process. The case set is
 * every categorical situation this op supports (group_size in {32,64,128},
 * zero-points on/off) crossed with a comprehensive list of
 * typical (M,K,N) shapes -- M in {1,16,64,128,512} (decode/GEMV through
 * several prefill points) round-robined across 4 representative real-model
 * (K,N) layer families (FFN gate/up-proj, attn-proj, FFN down-proj, o-proj) --
 * NOT the full M/K/N shape space, and not a blind M x KN cross (which would
 * multiply by the 6-way categorical cross below and blow the tier3 time
 * budget; see kShapes4's comment). COVERAGE=1|2|3 (default 3) only thins how
 * many typical shapes run; every tier still touches every
 * group_size/zero-points value. The CPU reference is multithreaded
 * (see genCase() below) so the wider shape set stays inside budget.
 *
 * Every tier also runs the W4A8 dp4a entry (hip_matmul_nbits_dp4a) at 2..9
 * rows; see dp4a_rows below.
 *
 * A:        FP16 row-major [M, K]
 * B_packed: uint4 packed [N, K/2]-ish (see kernel_ut spec below), each byte
 *           = 2 values (low nibble first), row padded to
 *           num_groups_k * (group_size/2) bytes (ONNX MatMulNBits convention)
 * scales:   FP16 [N, num_groups_k], per-column per-group
 * zeros:    FP16 [N, num_groups_k], per-column per-group zero point
 *           (optional; default zero point is 8 when absent)
 * C:        FP16 row-major [M, N]
 */
#include "../../common/ut_gpu_execution_scope.h"
#include <hip/hip_runtime.h>
#include "../../common/hip_adaptive_timing.h"
#include "../../common/ut_case_input.h"
#include "../../common/ut_matmul_nbits_rank_input.h"
#ifdef HIPDNN_UT_GPU_PHASE_HEADER
#include HIPDNN_UT_GPU_PHASE_HEADER
#elif !defined(HIPDNN_UT_GPU_PHASE_LINKED)
namespace hipdnn_ep_test {
struct GpuPhase { void begin() {} void finish(bool = false) {} void timingBegin() {} void timingEnd() {} };
}
#endif

#include <hip/hip_fp16.h>
#include "hip_arch_compat.h"
#include "hip_custom_kernels.h"

#ifndef HIPDNN_KERNEL_UT_LINKS_SHARED_KERNELS
#include "matmul_nbits_autotune.h"

#ifndef HIPDNN_LUT_LINKED_EXTERNALLY
// MODE=autotune, and MODE=lookup on a chip with no table: no FlatBuffers LUT is
// linked. Empty resolve() lets the kernel link and fall back to its runtime
// sweep, and extendedConfigsMeasured() is false, as on a device whose table
// names no extended entry, so that sweep times the original entries. MODE=lookup
// links the real matmul_nbits_autotune.cpp resolver instead (see Makefile),
// which defines these symbols, so this stub must not also define them.
namespace hipdnn_ep {
namespace matmul_nbits_autotune {
Result resolve(const Request&, WmmaValidator, GemvValidator, void*) { return {}; }
Stats stats() { return {}; }
bool extendedConfigsMeasured() { return false; }
}  // namespace matmul_nbits_autotune
}  // namespace hipdnn_ep
#else
// One-line C23 #embed of the real LUT .fb -- HIPDNN_LUT_FB is defined by a
// tiny Makefile-generated header (a plain #define, not a data file) so the
// path never has to survive hipcc's Windows -D quoting (which mangles
// embedded quote characters).
#include "lut_fb_path.h"
static const unsigned char kLutBlob0[] = {
#embed HIPDNN_LUT_FB
};
extern "C" const unsigned char* const kMatmulNbitsLutBlobs[1]   = { kLutBlob0 };
extern "C" const size_t               kMatmulNbitsLutBlobSizes[1] = { sizeof(kLutBlob0) };
extern "C" const size_t               kMatmulNbitsLutBlobCount    = 1;
#endif  // HIPDNN_LUT_LINKED_EXTERNALLY
#endif  // HIPDNN_KERNEL_UT_LINKS_SHARED_KERNELS

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

// ---- Tiny inline coverage-tier resolver + CSV writer (replaces
// unit_test/common/coverage.h + csv_writer.h) ----
namespace hipdnn_ep_test {
inline int resolveCoverageTier(int argc, char** argv, int default_tier = 3) {
  int tier = default_tier;
  if (const char* env = std::getenv("HIPDNN_UT_COVERAGE")) tier = std::atoi(env);
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--coverage") == 0 && i + 1 < argc)
      tier = std::atoi(argv[++i]);
  return tier < 1 ? 1 : (tier > 3 ? 3 : tier);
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
    const char* path = std::getenv("HIPDNN_RESULTS_CSV");
    if (!path || !path[0]) return;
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
  ~CsvWriter() { if (f_) std::fclose(f_); }
  void write(const CsvRow& r) {
    timing::emitCsvBinding(r.shape, r.config, r.verdict, r.rel_l2, r.time_ms);
    if (!f_) return;
    std::fprintf(f_, "%s,%s,%s,%s,%s,%s,%.6f,%.6e,%s\n",
                 env_or("HIPDNN_RESULTS_OP", "unknown"),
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
}  // namespace hipdnn_ep_test

// ---- Cold-cache timing ----
// In a model, a kernel's weights are read once per step and the rest of the
// model streams through the GPU caches before they are read again, so every
// launch reads them from DRAM. Back-to-back launches on one buffer find them in
// L2 / the Infinity Cache instead, and flushing the caches between launches
// does not restore DRAM reads either: a read-only flush leaves the reused lines
// resident, and a write flush leaves dirty lines for the timed launch to write
// back. So the timed launches rotate over copies of the weights, back to back,
// the way consecutive layers read their own: each copy is read again only after
// kColdRotationBytes of other copies. HIPDNN_KERNEL_UT_WARM=1 times one copy
// back to back instead.
namespace hipdnn_ep_test {
// Several times the largest last-level cache among the targets (96 MB on
// gfx1100).
constexpr size_t kColdRotationBytes = size_t(256) << 20;
// Untimed reads before the timed launches, so that the copies' initial fill
// has left the caches.
constexpr size_t kColdSettleBytes = size_t(128) << 20;
// Bounds the copies of operands of a few KB, whose launches are bound by
// latency rather than DRAM bandwidth; that many copies still keep each one out
// of L2 between its reads.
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
    if (warmTiming() || bytes_ == 0) return;
    count_ = 1 + static_cast<int>(std::min<size_t>(
                     kColdMaxCopies - 1,
                     (kColdRotationBytes + bytes_ - 1) / bytes_));
    stride_ = stride;
    if (hipMalloc(&slab_, stride_ * (count_ - 1)) != hipSuccess) {
      std::fprintf(stderr, "cold-cache copies do not fit; timing on warm caches\n");
      slab_ = nullptr;
      count_ = 1;
      return;
    }
    // Copy 1 from the buffers, then double the run of filled copies.
    for (size_t i = 0; i < parts_.size(); ++i)
      if (parts_[i].bytes)
        (void)hipMemcpy(part(1, i), parts_[i].src, parts_[i].bytes,
                        hipMemcpyDeviceToDevice);
    for (int filled = 1; filled < count_ - 1;) {
      const int more = std::min(filled, count_ - 1 - filled);
      (void)hipMemcpy(static_cast<char*>(slab_) + stride_ * filled, slab_,
                      stride_ * more, hipMemcpyDeviceToDevice);
      filled += more;
    }
  }
  ~ColdCopies() {
    if (slab_) (void)hipFree(slab_);
  }
  ColdCopies(const ColdCopies&) = delete;
  ColdCopies& operator=(const ColdCopies&) = delete;

  int count() const { return count_; }
  size_t bytes() const { return bytes_; }
  // Part `i` of copy `c`.
  void* part(int c, size_t i) const {
    if (c == 0 || parts_[i].bytes == 0) return const_cast<void*>(parts_[i].src);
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
// queued before the first one runs and the reading is the GPU's time rather
// than the host's submission rate. Gives up after about 0.25 s in case the
// queue cannot take all the launches.
__global__ void holdStreamKernel(const volatile int* release) {
  for (int spin = 0; spin < (1 << 16) && *release == 0; ++spin)
    __builtin_amdgcn_s_sleep(127);
}

// Host-mapped release flag for holdStreamKernel, or null if it is unavailable.
// Coherent, so the spinning kernel sees the host's write without a flush.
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

// The shared UT policy selects the actual call count from a device pilot.
// launch(c) invokes the complete op with operand copy c.
template <class Launch>
double rotatedMeanMs(hipStream_t stream, int /*legacy_iters*/, const ColdCopies& copies,
                     Launch&& launch, const timing::RankOptions* ranking = nullptr) {
  return timing::adaptiveRotatedMeanMs(
      stream, copies, launch, holdReleaseFlag(),
      [&](const int* flag) { holdStreamKernel<<<1, 1, 0, stream>>>(flag); },
      warmTiming(), kColdSettleBytes, "matmul_nbits_fp16_wu4", nullptr, timing::NoPreparation{}, ranking);
}
}  // namespace hipdnn_ep_test

// `name` in this executable's directory. The capture file must not follow the
// working directory: started anywhere but the leaf directory, a relative
// "out/..." names a folder that is not there, freopen() fails and leaves
// stderr closed, and the next diagnostic ends the process with 0xC0000409
// before it prints anything.
static std::string beside_exe(const char* name) {
  char* exe = nullptr;
  if (_get_pgmptr(&exe) != 0 || !exe) return name;
  const std::string path(exe);
  const size_t slash = path.find_last_of("\\/");
  return slash == std::string::npos ? name : path.substr(0, slash + 1) + name;
}

// Runs `fn` and returns the stderr lines it produced. The kernels log from
// custom_kernels_<arch>.dll, which links its own static CRT: its stderr is the
// handle this process started with, so freopen() here would not move it.
// hipdnn-kernel-ut.exe starts each leaf with stderr on the file named in
// HIPDNN_KERNEL_UT_STDERR, and this reads back what `fn` appended. Started any
// other way, the leaf falls back to freopen(), which captures the kernels only
// when they are linked into this executable (the local make build).
template <typename Fn>
static std::vector<std::string> capture_stderr(Fn&& fn) {
  static const std::string capture = beside_exe("_config_capture.tmp");
  const char* const kCapture = capture.c_str();
  const char* leaf_stderr = std::getenv("HIPDNN_KERNEL_UT_STDERR");
  const bool redirect = !leaf_stderr || !leaf_stderr[0];
  const char* path = redirect ? kCapture : leaf_stderr;
  std::streamoff start = 0;
  std::fflush(stderr);
  if (redirect) {
    if (!std::freopen(kCapture, "w", stderr)) {
      std::freopen("CON", "w", stderr);  // the failed freopen closed it
      fn();
      return {};
    }
  } else {
    std::ifstream log(path, std::ios::binary | std::ios::ate);
    if (log) start = log.tellg();
  }
  fn();
  std::fflush(stderr);
  if (redirect) std::freopen("CON", "w", stderr);

  std::vector<std::string> lines;
  {
    // Scoped so the stream is closed before the remove below; Windows refuses
    // to delete a file that is still open.
    std::ifstream log(path, std::ios::binary);
    log.seekg(start);
    for (std::string line; std::getline(log, line);) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      lines.push_back(line);
    }
  }
  if (redirect) std::remove(kCapture);
  return lines;
}

// Reports which config the op actually ran, read back from its own
// HIPDNN_MATMUL_LUT_LOG / HIPDNN_MATMUL_AUTOTUNE_LOG output rather than guessed
// from the mode. The op logs a selection only on the first encounter with a
// tune key, so a later case sharing that key reuses the earlier selection
// silently -- hence the memo, which keeps every row attributable to a real
// config.
template <typename Fn>
static std::string capture_selected_config(const char* tune_key, Fn&& launch) {
  static std::map<std::string, std::string> selected_by_key;
  _putenv_s("HIPDNN_MATMUL_AUTOTUNE_LOG", "1");
  _putenv_s("HIPDNN_MATMUL_LUT_LOG", "1");

  std::string lut, tuned;
  for (const std::string& line : capture_stderr(launch)) {
    if (line.find("LUT hit") != std::string::npos) {
      // The op prints the table's Source as a number; name it the way
      // matmul_nbits_autotune.h does.
      static const char* const kSources[] = {"none", "exact", "nearest",
                                             "fallback", "interval"};
      int src = -1;
      double distance = 0.0;
      const size_t tier = line.find("(src=");
      if (tier != std::string::npos)
        std::sscanf(line.c_str() + tier, "(src=%d d=%lf)", &src, &distance);
      char source[48];
      std::snprintf(source, sizeof(source), " (%s d=%.3f)",
                    src >= 0 && src < 5 ? kSources[src] : "unknown", distance);
      lut = "lookup:" + line.substr(line.find("config[")) + source;
    } else if (line.find("best config[") != std::string::npos) {
      tuned = "autotune:" + line.substr(line.find("best config["));
      // Drop the tuner's own "(x ms/iter)": it is a peak sample taken under
      // the clock state of the sweep, not this row's time_ms, and showing
      // both invites reading them as the same measurement.
      const size_t timing = tuned.rfind(" (");
      if (timing != std::string::npos &&
          tuned.find("ms/iter", timing) != std::string::npos)
        tuned.erase(timing);
    }
  }

  std::string selected = !lut.empty() ? lut : tuned;
  if (selected.empty()) {
    auto it = selected_by_key.find(tune_key);
    // Nothing logged and nothing remembered: the op printed no diagnostic for
    // this config, a gap to fix rather than a result.
    if (it == selected_by_key.end()) return "unlogged";
    selected = it->second;
  } else {
    selected_by_key[tune_key] = selected;
  }
  std::replace(selected.begin(), selected.end(), ',', ';');
  return selected;
}

static float half_to_float(__half h) {
  uint16_t bits;
  std::memcpy(&bits, &h, sizeof(bits));
  uint32_t sign = (bits >> 15) & 1;
  uint32_t exp = (bits >> 10) & 0x1F;
  uint32_t mant = bits & 0x3FF;
  uint32_t f;
  if (exp == 0) {
    if (mant == 0) f = sign << 31;
    else {
      exp = 1;
      while (!(mant & 0x400)) { mant <<= 1; exp--; }
      mant &= 0x3FF;
      f = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    }
  } else if (exp == 31) f = (sign << 31) | (0xFFu << 23) | (mant << 13);
  else f = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
  float result;
  std::memcpy(&result, &f, sizeof(result));
  return result;
}

static __half float_to_half(float x) {
  uint32_t f;
  std::memcpy(&f, &x, 4);
  uint32_t s = (f >> 31) & 1;
  int e = (int)((f >> 23) & 0xff) - 127 + 15;
  uint32_t m = f & 0x7fffff;
  uint16_t bits;
  if (e <= 0) bits = (uint16_t)(s << 15);
  else if (e >= 31) bits = (uint16_t)((s << 15) | 0x7c00);
  else bits = (uint16_t)((s << 15) | (e << 10) | (m >> 13));
  __half h;
  std::memcpy(&h, &bits, 2);
  return h;
}

#define HIP_CHECK(call)                                                     \
    do {                                                                    \
        hipError_t err = (call);                                            \
        if (err != hipSuccess) {                                            \
            std::fprintf(stderr, "HIP error at %s:%d code=%d \"%s\"\n",     \
                         __FILE__, __LINE__, err, hipGetErrorString(err));   \
            std::exit(1);                                                   \
        }                                                                   \
    } while (0)

// ============================================================
// In-process data generation + CPU fp32 reference (no python, no disk I/O).
// Mirrors the uint4 nibble-packing + dequant convention this repo's
// gen_data.py generators used: B is randint(0,16) per element, packed
// low-nibble-first into num_groups_k*(group_size/2) bytes/row (the ONNX
// MatMulNBits blob layout -- the last group is padded to a full group_size
// even when K % group_size != 0); scales are uniform(0.01,0.05); zeros (when
// present) are integers in [7,9] cast to fp16; dequant is
// (B - zp) * scale, default zp = 8 when zeros are absent.
// ============================================================
struct CaseData {
  std::vector<__half> A16;
  std::vector<float> A32;
  std::vector<uint8_t> Bpacked;
  std::vector<__half> scales;
  std::vector<__half> zeros;
  std::vector<__half> Cref16;
  std::vector<float> Cref32;
};

// frac_zp draws fp16 zero points with a fractional part (AWQ/GPTQ exports);
// the reference uses the fp16-rounded value the kernel reads.
static void genCase(int M, int K, int N, int gs, bool zero, bool fp32,
                    unsigned seed, CaseData& out, bool frac_zp = false) {
  const int num_groups_k = (K + gs - 1) / gs;
  const int row_bytes = num_groups_k * (gs / 2);

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> adist(-0.5f, 0.5f);
  std::uniform_int_distribution<int> bdist(0, 15);
  std::uniform_real_distribution<float> sdist(0.01f, 0.05f);
  std::uniform_int_distribution<int> zdist(7, 9);
  std::uniform_real_distribution<float> zfdist(6.0f, 10.0f);

  std::vector<float> A(static_cast<size_t>(M) * K);
  for (auto& v : A) v = adist(rng);

  std::vector<uint8_t> Bq(static_cast<size_t>(N) * K);
  for (auto& v : Bq) v = static_cast<uint8_t>(bdist(rng));

  std::vector<float> scalesF(static_cast<size_t>(N) * num_groups_k);
  for (auto& v : scalesF) v = sdist(rng);

  std::vector<float> zerosF;
  if (zero) {
    zerosF.resize(static_cast<size_t>(N) * num_groups_k);
    for (auto& v : zerosF)
      v = frac_zp ? half_to_float(float_to_half(zfdist(rng))) : static_cast<float>(zdist(rng));
  }

  out.Bpacked.assign(static_cast<size_t>(N) * row_bytes, 0);
  for (int n = 0; n < N; ++n) {
    const uint8_t* row = &Bq[static_cast<size_t>(n) * K];
    uint8_t* prow = &out.Bpacked[static_cast<size_t>(n) * row_bytes];
    for (int k2 = 0; k2 < K / 2; ++k2)
      prow[k2] = static_cast<uint8_t>(row[2 * k2] | (row[2 * k2 + 1] << 4));
  }

  out.scales.resize(scalesF.size());
  for (size_t i = 0; i < scalesF.size(); ++i) out.scales[i] = float_to_half(scalesF[i]);
  if (zero) {
    out.zeros.resize(zerosF.size());
    for (size_t i = 0; i < zerosF.size(); ++i) out.zeros[i] = float_to_half(zerosF[i]);
  }

  // fp32 reference: C[m,n] = sum_k A[m,k] * (Bq[n,k] - zp) * scale. Threaded
  // over N (each output column is independent, no cross-column state) so the
  // wider M/K/N shapes in the coverage sweep (buildCases() below) stay
  // inside the shared ~30 min tier3 budget across all UT leaves -- see
  // unit_test/GUIDELINES.md "Shape coverage".
  std::vector<float> Cref(static_cast<size_t>(M) * N, 0.0f);
  auto refColumns = [&](int n0, int n1) {
    for (int n = n0; n < n1; ++n) {
      const uint8_t* row = &Bq[static_cast<size_t>(n) * K];
      const float* srow = &scalesF[static_cast<size_t>(n) * num_groups_k];
      const float* zrow = zero ? &zerosF[static_cast<size_t>(n) * num_groups_k] : nullptr;
      for (int m = 0; m < M; ++m) {
        const float* arow = &A[static_cast<size_t>(m) * K];
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
          const int g = k / gs;
          const float zp = zero ? zrow[g] : 8.0f;
          acc += arow[k] * (static_cast<float>(row[k]) - zp) * srow[g];
        }
        Cref[static_cast<size_t>(m) * N + n] = acc;
      }
    }
  };
  {
    const unsigned hw = std::thread::hardware_concurrency();
    const unsigned nthreads = std::min<unsigned>(hw ? hw : 4u,
                                                  N > 0 ? static_cast<unsigned>(N) : 1u);
    if (nthreads <= 1 || N < 64) {
      refColumns(0, N);
    } else {
      std::vector<std::thread> pool;
      const int chunk = (N + static_cast<int>(nthreads) - 1) / static_cast<int>(nthreads);
      for (unsigned t = 0; t < nthreads; ++t) {
        const int n0 = static_cast<int>(t) * chunk;
        const int n1 = std::min(N, n0 + chunk);
        if (n0 >= n1) break;
        pool.emplace_back(refColumns, n0, n1);
      }
      for (auto& th : pool) th.join();
    }
  }

  if (fp32) {
    out.A32.resize(A.size());
    for (size_t i = 0; i < A.size(); ++i) out.A32[i] = A[i];
    out.Cref32 = std::move(Cref);
  } else {
    out.A16.resize(A.size());
    for (size_t i = 0; i < A.size(); ++i) out.A16[i] = float_to_half(A[i]);
    out.Cref16.resize(Cref.size());
    for (size_t i = 0; i < Cref.size(); ++i) out.Cref16[i] = float_to_half(Cref[i]);
  }
}

// ============================================================
// Categorical situations (group_size x zero-points) -- ALWAYS run in full,
// every tier -- crossed with a comprehensive typical-shape list. Every shape
// below is ALSO crossed with the full 6-way group_size x zero-points set in
// buildCases(), so the shape list size directly multiplies total
// CPU-reference cost by 6 -- see genCase() above, which is
// O(M*K*N) per case (now multithreaded over N so this stays affordable).
// ============================================================
namespace sweep {

struct Shape { int M, K, N; };
// tier3: M in {1,16,64,128,512} (decode through several prefill points)
// round-robined -- not a full M x KN cross -- across 4 representative
// real-model (K,N) layer families: FFN gate/up-proj, attn-proj (K=2880
// exercises the group_size zero-padding path: not a multiple of 64/128), FFN
// down-proj, and a square o-proj/attn-combine shape. M=1 (decode, cheap)
// touches all 4 families; M=16/128 touch gate/up-proj + attn-proj; M=64/512
// touch down-proj + o-proj -- every M value and every (K,N) family appears at
// least once without paying for the full M x KN cross (5x4=20 shapes would
// multiply the already-6x categorical cross to 120 cases/leaf).
static const Shape kShapes4[] = {
    {1,   4096,  11008},  // decode, FFN gate/up-proj (K=hidden, N=intermediate)
    {1,   2880,  5120},   // decode, attn-proj (group_size zero-padding path)
    {1,   11008, 4096},   // decode, FFN down-proj (K=intermediate, N=hidden)
    {1,   4096,  4096},   // decode, o-proj / square attn-proj
    {16,  4096,  11008},  // prefill, gate/up-proj
    {16,  2880,  5120},   // prefill, attn-proj
    {64,  11008, 4096},   // prefill, down-proj
    {64,  4096,  4096},   // prefill, o-proj
    {128, 4096,  11008},  // prefill, gate/up-proj
    {128, 2880,  5120},   // prefill, attn-proj
    {512, 11008, 4096},   // prefill, down-proj
    {512, 4096,  4096},   // prefill, o-proj
};
// tier2 (~65%): all 4 M=1 (decode) families + one mid-M point for each of
// M=16/64/128/512, still touching every (K,N) family at least once.
static const Shape kShapes3[] = {
    kShapes4[0], kShapes4[1], kShapes4[2], kShapes4[3],
    kShapes4[5], kShapes4[6], kShapes4[9], kShapes4[11],
};
// tier1: M=1 (smallest family) + one M>1 point -- "1 decode + 1 prefill".
static const Shape kShapes2[] = {kShapes4[1], kShapes4[6]};

static const int kGsArray[] = {32, 64, 128};
static const bool kZeroArray[] = {true, false};
// The leaf's activation and output dtype: X and Y in its name.
static constexpr bool kFp32 = false;

struct Case {
  int M, K, N, gs;
  bool zero, fp32;
  int route = 0;  // 0: nbits, 1: dp4a, 2: padrow
  bool zp_u8 = false;
  int b_row_bytes = 0;  // legacy explicit padded-stride spelling
};

static std::vector<Case> buildCases(int tier) {
  const Shape* shapes = tier == 1 ? kShapes2 : tier == 2 ? kShapes3 : kShapes4;
  const size_t n_shapes = tier == 1 ? sizeof(kShapes2) / sizeof(kShapes2[0])
                        : tier == 2 ? sizeof(kShapes3) / sizeof(kShapes3[0])
                                    : sizeof(kShapes4) / sizeof(kShapes4[0]);
  std::vector<Case> out;
  for (int gs : kGsArray)
    for (bool zero : kZeroArray)
      for (size_t si = 0; si < n_shapes; ++si)
        out.push_back({shapes[si].M, shapes[si].K, shapes[si].N, gs, zero, kFp32});
  return out;
}

static bool runOne(const Case& c, int idx, const hipdnn_ep_test::timing::RankRow* rank_row = nullptr) {
  char timing_shape[160];
  std::snprintf(timing_shape, sizeof(timing_shape), "M%d_N%d_K%d_gs%d%s",
                c.M, c.N, c.K, c.gs, c.zero ? "" : "_noz");
  if (c.zero && c.zp_u8) std::strcat(timing_shape, "_zpu8");
  if (c.route == 1) std::strcat(timing_shape, "_dp4a");
  if (c.route == 2) std::strcat(timing_shape, "_padrow");
  if (c.b_row_bytes) std::strcat(timing_shape, ("_p" + std::to_string(c.b_row_bytes)).c_str());
  const char* entry = c.route == 1 ? "hip_matmul_nbits_dp4a" :
      c.route == 2 ? "hip_matmul_nbits_u4_wmma_padrow" : "hip_matmul_nbits";
  hipdnn_ep_test::timing::CaseScope timing_case("matmul_nbits/Xfp16_Wu4_Yfp16", timing_shape, entry);
  const UtNbitsShape rank_shape{c.M, c.N, c.K, 4, c.gs, c.zero ? 1 : 0, 2, c.b_row_bytes};
  if (rank_row && std::getenv("HIPDNN_UT_RANK_CATALOG")) {
#ifdef HIPDNN_UT_RANK_NBITS_ADAPTER
    hipdnn_ep_test::timing::printNbitsCatalog(rank_shape);
    return true;
#else
    throw std::runtime_error("UT rank: MatMulNBits catalog requires standalone RANK=1 build");
#endif
  }
  if (rank_row && (c.route == 1 || c.zp_u8))
    throw std::invalid_argument("UT ranking does not represent custom route/zero-point inputs");
  std::string pinned_config;
  const char* pin = std::getenv((c.route == 1) ? "HIPDNN_EP_MATMUL_DP4A_CFG" : "HIPDNN_MATMUL_NBITS_WMMA_CFG");
  if (pin && *pin) {
    const int cfg = std::atoi(pin);
    if (!(c.route == 1)) {
      HipMatmulNBitsWmmaConfigDesc dsc{};
      if (hip_matmul_nbits_u4_wmma_config_desc(cfg, &dsc) != 0 ||
          dsc.bk <= 0 || c.K % dsc.bk ||
          (!dsc.ext && dsc.bn < 64 && c.N > 2 * dsc.bn) ||
          c.gs % (dsc.bn * dsc.bk / ((dsc.bm / (16 * dsc.wt_m)) * (dsc.bn / (16 * dsc.wt_n)) * 32)) ||
          (dsc.ext && !hip_matmul_nbits_u4_wmma_ext_device()) ||
          ((c.route == 2) && !dsc.fused)) {
        std::fprintf(stderr, "illegal pinned WMMA config %d\n", cfg);
        return false;
      } else {
        char desc[180];
        std::snprintf(desc, sizeof(desc), "pin_config%d_bm%d_bn%d_sw%d_wt%dx%d_bk%d_fused%d_ext%d_var%d",
                      cfg, dsc.bm, dsc.bn, dsc.swizzle_n, dsc.wt_m, dsc.wt_n,
                      dsc.bk, dsc.fused, dsc.ext, dsc.variant);
        pinned_config = desc;
      }
    } else {
      pinned_config = "dp4a_pin_config" + std::to_string(cfg);
    }
  }
  if (rank_row && !pinned_config.empty())
    throw std::invalid_argument("UT ranking cannot run with an environment-pinned config");
  CaseData d;
  genCase(c.M, c.K, c.N, c.gs, c.zero, c.fp32, /*seed=*/1000u + idx, d);

  const size_t countA = static_cast<size_t>(c.M) * c.K;
  const size_t countC = static_cast<size_t>(c.M) * c.N;
  const size_t elem = c.fp32 ? 4 : 2;

  hipdnn_ep_test::GpuExecutionScope gpu_execution([] { HIP_CHECK(hipDeviceSynchronize()); });
  hipdnn_ep_test::GpuPhase gpu_phase;
  gpu_phase.begin();
  void *dA = nullptr, *dC = nullptr;
  __half* dS = nullptr;
  __half* dZ = nullptr;
  uint8_t* dB = nullptr;
  HIP_CHECK(hipMalloc(&dA, countA * elem));
  HIP_CHECK(hipMalloc(&dB, d.Bpacked.size()));
  HIP_CHECK(hipMalloc(&dS, d.scales.size() * sizeof(__half)));
  if (c.zero) HIP_CHECK(hipMalloc(&dZ, d.zeros.size() * sizeof(__half)));
  HIP_CHECK(hipMalloc(&dC, countC * elem));
  HIP_CHECK(hipMemcpy(dA, c.fp32 ? (void*)d.A32.data() : (void*)d.A16.data(),
                      countA * elem, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dB, d.Bpacked.data(), d.Bpacked.size(), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dS, d.scales.data(), d.scales.size() * sizeof(__half), hipMemcpyHostToDevice));
  if (c.zero) HIP_CHECK(hipMemcpy(dZ, d.zeros.data(), d.zeros.size() * sizeof(__half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemset(dC, 0, countC * elem));

  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  // Mirror the EP's per-weight packed-zero conversion outside timing.
  void* zero_u8 = nullptr;
  if (c.zero && c.zp_u8) {
    const int groups = (c.K + c.gs - 1) / c.gs;
    const size_t stride = (static_cast<size_t>(groups) + 1) / 2;
    std::vector<uint8_t> packed(static_cast<size_t>(c.N) * stride, 0);
    for (int n = 0; n < c.N; ++n)
      for (int g = 0; g < groups; ++g) {
        const auto z = static_cast<uint8_t>(half_to_float(d.zeros[static_cast<size_t>(n) * groups + g]));
        packed[static_cast<size_t>(n) * stride + g / 2] |= static_cast<uint8_t>(z << (4 * (g & 1)));
      }
    void* device_packed = nullptr;
    HIP_CHECK(hipMalloc(&device_packed, packed.size()));
    HIP_CHECK(hipMemcpy(device_packed, packed.data(), packed.size(), hipMemcpyHostToDevice));
    if (c.route == 1) {
      HIP_CHECK(hipMalloc(&zero_u8, d.zeros.size()));
      hip_matmul_nbits_unpack_zp_u8(stream, device_packed, zero_u8, c.N, groups);
    } else {
      hip_matmul_nbits_convert_zp_fp16(stream, device_packed, dZ, c.N, groups);
    }
    HIP_CHECK(hipGetLastError());
    HIP_CHECK(hipStreamSynchronize(stream));
    HIP_CHECK(hipFree(device_packed));
  }
  void* dp4a_scratch = nullptr;
  const size_t scale_offset = (static_cast<size_t>(c.M) * c.K + 63) & ~size_t(63);
  if (c.route == 1)
    HIP_CHECK(hipMalloc(&dp4a_scratch, scale_offset + static_cast<size_t>(c.M) * ((c.K + c.gs - 1) / c.gs) * sizeof(float)));
  const void* active_zeros = c.route == 1 ? zero_u8 : static_cast<void*>(dZ);
  const size_t zero_bytes = c.zero ? d.zeros.size() * (c.route == 1 ? 1 : sizeof(__half)) : 0;
  auto invoke = [&](const void* b, const void* scales, const void* zeros) {
    if (c.route == 1)
      return hip_matmul_nbits_dp4a(stream, dA, b, scales, zeros, nullptr, dC,
                                  c.M, c.N, c.K, c.gs, dp4a_scratch,
                                  static_cast<char*>(dp4a_scratch) + scale_offset);
    if (c.route == 2) {
      const int rc = hip_matmul_nbits_u4_wmma_padrow(
          stream, -1, c.M, c.N, c.K, c.gs, dA, c.K, b, scales, zeros, dC, c.N);
      if (rc != -1) return rc;
      // Same bounded-scratch/unsupported-config fallback as the EP wrapper.
    }
    return hip_matmul_nbits(stream, dA, b, scales, zeros, nullptr, dC,
                            c.M, c.N, c.K, 1, 4, c.gs,
                            static_cast<int>(elem), 2, nullptr, nullptr);
  };
  auto launch = [&]() { return invoke(dB, dS, c.zero ? active_zeros : nullptr); };

  // 3 calls: first triggers this shape's autotune search / LUT resolve
  // (cached after), the rest are correctness-check warmup.
  int status = 0;
  char tune_key[64];
  std::snprintf(tune_key, sizeof(tune_key), "%dx%dx%d_gs%d_%s", c.M, c.N, c.K,
                c.gs, c.zero ? "z" : "noz");
  std::string selected_config = capture_selected_config(tune_key, [&] {
    for (int w = 0; w < 3; ++w) status = launch();
    HIP_CHECK(hipStreamSynchronize(stream));
  });

  if (rank_row) {
#ifndef HIPDNN_UT_RANK_NBITS_ADAPTER
    throw std::runtime_error("UT rank: MatMulNBits requires standalone RANK=1 build");
#else
    if (status != 0) throw std::runtime_error("UT rank: no-LUT default launch failed");
    {
    const hipdnn_ep_test::ColdCopies weights(
        {{dB, d.Bpacked.size()}, {dS, d.scales.size() * sizeof(__half)},
         {dZ, c.zero ? d.zeros.size() * sizeof(d.zeros[0]) : 0}});
    auto validate = [&]() {
      HIP_CHECK(hipMemset(dC, 0, countC * elem));
      if (launch() != 0) throw std::runtime_error("UT rank: candidate launch failed");
      HIP_CHECK(hipStreamSynchronize(stream));
      std::vector<uint8_t> raw(countC * elem);
      HIP_CHECK(hipMemcpy(raw.data(), dC, raw.size(), hipMemcpyDeviceToHost));
      double ssd = 0.0, ssr = 0.0;
      for (size_t i = 0; i < countC; ++i) {
        const float g = c.fp32 ? reinterpret_cast<const float*>(raw.data())[i]
                              : half_to_float(reinterpret_cast<const __half*>(raw.data())[i]);
        const float r = c.fp32 ? d.Cref32[i] : half_to_float(d.Cref16[i]);
        const float diff = std::fabs(g - r);
        if (!(diff <= std::fabs(r) * 0.05f + 0.1f))
          throw std::runtime_error("UT rank: candidate CPU reference FAIL");
        ssd += double(diff) * diff; ssr += double(r) * r;
      }
      return ssr > 0.0 ? std::sqrt(ssd / ssr) : std::sqrt(ssd);
    };
    const auto options = hipdnn_ep_test::timing::nbitsRankOptions(rank_shape, *rank_row, validate);
    hipdnn_ep_test::rotatedMeanMs(stream, 0, weights, [&](int i) {
      return invoke(weights.part(i, 0), weights.part(i, 1),
                    c.zero ? weights.part(i, 2) : nullptr);
    }, &options);
    }
    hipFree(dA); hipFree(dB); hipFree(dS); if (dZ) hipFree(dZ); hipFree(dC);
    HIP_CHECK(hipStreamDestroy(stream));
    gpu_phase.finish(true);
    return true;
#endif
  }

  if (!pinned_config.empty()) selected_config = pinned_config;
  double avg_ms = 0.0;
  if (status == 0) {
    constexpr int kIters = 20;
    // The weight side is what a model streams from DRAM; the activation and
    // the output stay single, as they do in a model.
    const hipdnn_ep_test::ColdCopies weights(
        {{dB, d.Bpacked.size()},
         {dS, d.scales.size() * sizeof(__half)},
         {active_zeros, zero_bytes}});
    gpu_phase.timingBegin();
    avg_ms = hipdnn_ep_test::rotatedMeanMs(stream, kIters, weights, [&](int i) {
      return invoke(weights.part(i, 0), weights.part(i, 1),
                    c.zero ? weights.part(i, 2) : nullptr);
    });
    gpu_phase.timingEnd();
  }

  std::vector<uint8_t> raw(countC * elem);
  if (status == 0)
    HIP_CHECK(hipMemcpy(raw.data(), dC, countC * elem, hipMemcpyDeviceToHost));
  hipFree(dA);
  hipFree(dB);
  hipFree(dS);
  if (dZ) hipFree(dZ);
  if (zero_u8) HIP_CHECK(hipFree(zero_u8));
  if (dp4a_scratch) HIP_CHECK(hipFree(dp4a_scratch));
  hipFree(dC);
  hipStreamDestroy(stream);
  gpu_phase.finish(true);
  gpu_execution.finish();
  bool pass = (status == 0);
  double rel_l2 = 0.0;
  if (status == 0) {
    double ssd = 0.0, ssr = 0.0;
    int errors = 0;
    for (size_t i = 0; i < countC; ++i) {
      const float gpu_val = c.fp32 ? reinterpret_cast<float*>(raw.data())[i]
                                    : half_to_float(reinterpret_cast<__half*>(raw.data())[i]);
      const float ref_val = c.fp32 ? d.Cref32[i] : half_to_float(d.Cref16[i]);
      const float diff = std::fabs(gpu_val - ref_val);
      const float tol = std::fabs(ref_val) * 0.05f + 0.1f;
      if (!(diff <= tol) || !std::isfinite(gpu_val)) ++errors;
      ssd += (double)diff * diff;
      ssr += (double)ref_val * ref_val;
    }
    rel_l2 = ssr > 0.0 ? std::sqrt(ssd / ssr) : std::sqrt(ssd);
    pass = (errors == 0) && std::isfinite(rel_l2);
  }

  std::printf("  M=%d N=%d K=%d gs=%d zero=%d dtype=%s  status=%d  %.4f ms  relL2=%.3e  %s\n",
              c.M, c.N, c.K, c.gs, c.zero, c.fp32 ? "fp32" : "fp16", status,
              avg_ms, rel_l2, pass ? "PASS" : "*** FAIL ***");

  {
    using namespace hipdnn_ep_test;
    CsvWriter csv;
    char shape_buf[96];
    std::snprintf(shape_buf, sizeof(shape_buf), "M%d_N%d_K%d_gs%d%s", c.M, c.N,
                 c.K, c.gs, c.zero ? "" : "_noz");
    CsvRow row;
    row.shape = timing_shape;
    row.config = selected_config;
    row.time_ms = avg_ms;
    row.rel_l2 = rel_l2;
    row.verdict = pass ? "PASS" : "FAIL";
    csv.write(row);
  }


  return pass;
}

static int run(int coverage_tier) {
  std::vector<Case> cases = buildCases(coverage_tier);
  std::printf("coverage=%d -> running %zu matmul_nbits cases (3 group_size x "
             "2 zero-points x typical shapes)\n",
             coverage_tier, cases.size());
  int fail = 0;
  for (size_t i = 0; i < cases.size(); ++i)
    if (!runOne(cases[i], static_cast<int>(i))) ++fail;
  std::printf("\nCoverage sweep done: %zu cases, %d failed\n", cases.size(), fail);
  std::printf("%s\n", fail == 0 ? "ALL PASS" : "SOME FAILED");
  return fail == 0 ? 0 : 1;
}

}  // namespace sweep

// ============================================================
// Forced extended entries. Every WMMA_EXT_CONFIGS entry is run by index
// through hip_matmul_nbits_u4_wmma_run_config, which refuses a config that
// does not serve the shape instead of substituting another, so a pass here
// means that entry's kernel produced the result. Each runs on a tile-exact and
// a ragged M x N, group sizes 32 and 128, with and without zero points, at the
// arrival pitch and with 128- and 256-byte row pads, against the CPU
// reference. The LUT may stop selecting an entry; this keeps all of them
// checked. An entry that serves none of the cases fails.
// ============================================================
namespace forced {

static int run() {
  const int count = hip_matmul_nbits_u4_wmma_config_count();
  constexpr int K = 512;
  const int pads[] = {0, 128, 256};
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  // Entries with the same tile share their shapes, and the CPU reference is
  // the expensive part, so each (M, N, group size, zero points) is generated
  // once and reused by every entry that runs it.
  std::map<std::tuple<int, int, int, bool>, CaseData> cases;
  int entries = 0, fail = 0;
  std::string never_ran;
  for (int cfg = 0; cfg < count; ++cfg) {
    HipMatmulNBitsWmmaConfigDesc t{};
    if (hip_matmul_nbits_u4_wmma_config_desc(cfg, &t) != 0 || !t.ext) continue;
    ++entries;
    int ran = 0;
    const int shapes[2][2] = {{2 * t.bm, 2 * t.bn}, {2 * t.bm - 5, 2 * t.bn - 16}};
    for (const auto& mn : shapes) {
      const int M = mn[0], N = mn[1];
      for (int gs : {32, 128}) {
        for (bool zero : {true, false}) {
          auto it = cases.find(std::make_tuple(M, N, gs, zero));
          if (it == cases.end()) {
            it = cases.emplace(std::make_tuple(M, N, gs, zero), CaseData{}).first;
            genCase(M, K, N, gs, zero, /*fp32=*/false,
                    /*seed=*/7000u + static_cast<unsigned>(cases.size()), it->second);
          }
          const CaseData& d = it->second;
          const int row_bytes = K / 2;
          void *dA = nullptr, *dB = nullptr, *dS = nullptr, *dZ = nullptr, *dC = nullptr;
          HIP_CHECK(hipMalloc(&dA, d.A16.size() * sizeof(__half)));
          HIP_CHECK(hipMalloc(&dS, d.scales.size() * sizeof(__half)));
          HIP_CHECK(hipMalloc(&dB, static_cast<size_t>(N) * (row_bytes + 256)));
          HIP_CHECK(hipMalloc(&dC, static_cast<size_t>(M) * N * sizeof(__half)));
          if (zero) HIP_CHECK(hipMalloc(&dZ, d.zeros.size() * sizeof(__half)));
          HIP_CHECK(hipMemcpy(dA, d.A16.data(), d.A16.size() * sizeof(__half),
                              hipMemcpyHostToDevice));
          HIP_CHECK(hipMemcpy(dS, d.scales.data(), d.scales.size() * sizeof(__half),
                              hipMemcpyHostToDevice));
          if (zero)
            HIP_CHECK(hipMemcpy(dZ, d.zeros.data(), d.zeros.size() * sizeof(__half),
                                hipMemcpyHostToDevice));
          for (int pad : pads) {
            const int pitch = row_bytes + pad;
            std::vector<uint8_t> b(static_cast<size_t>(N) * pitch, 0xAB);
            for (int n = 0; n < N; ++n)
              std::memcpy(&b[static_cast<size_t>(n) * pitch],
                          &d.Bpacked[static_cast<size_t>(n) * row_bytes], row_bytes);
            HIP_CHECK(hipMemcpy(dB, b.data(), b.size(), hipMemcpyHostToDevice));
            // 0xFFFF is an fp16 NaN: an output the kernel never writes fails.
            HIP_CHECK(hipMemset(dC, 0xFF, static_cast<size_t>(M) * N * sizeof(__half)));
            const int rc = hip_matmul_nbits_u4_wmma_run_config(
                stream, cfg, M, N, K, gs, dA, K, dB, dS, zero ? dZ : nullptr, dC, N,
                pad ? pitch : 0);
            if (rc == -2) continue;  // this entry does not serve the shape
            HIP_CHECK(hipStreamSynchronize(stream));
            int errors = 0;
            double ssd = 0.0, ssr = 0.0;
            std::vector<__half> out(static_cast<size_t>(M) * N);
            if (rc == 0) {
              HIP_CHECK(hipMemcpy(out.data(), dC, out.size() * sizeof(__half),
                                  hipMemcpyDeviceToHost));
              for (size_t i = 0; i < out.size(); ++i) {
                const float g = half_to_float(out[i]);
                const float r = half_to_float(d.Cref16[i]);
                const float diff = std::fabs(g - r);
                if (!(diff <= std::fabs(r) * 0.05f + 0.1f)) ++errors;
                ssd += static_cast<double>(diff) * diff;
                ssr += static_cast<double>(r) * r;
              }
            }
            const bool pass = rc == 0 && errors == 0;
            ++ran;
            if (!pass) ++fail;
            std::printf("  forced cfg[%d] %dx%d WT%dx%d BK%d var=%d  M=%d N=%d K=%d gs=%d "
                        "zero=%d pad=%d  rc=%d  relL2=%.3e  %s\n",
                        cfg, t.bm, t.bn, t.wt_m, t.wt_n, t.bk, t.variant, M, N, K, gs,
                        zero, pad, rc, ssr > 0.0 ? std::sqrt(ssd / ssr) : std::sqrt(ssd),
                        pass ? "PASS" : "*** FAIL ***");
          }
          hipFree(dA);
          hipFree(dB);
          hipFree(dS);
          if (dZ) hipFree(dZ);
          hipFree(dC);
        }
      }
    }
    if (ran == 0) {
      ++fail;
      never_ran += " " + std::to_string(cfg);
    }
  }
  HIP_CHECK(hipStreamDestroy(stream));
  std::printf("\nForced extended entries: %d entries, %zu reference cases, %d failed%s%s\n",
              entries, cases.size(), fail, never_ran.empty() ? "" : "; served no case:",
              never_ran.c_str());
  return entries > 0 && fail == 0 ? 0 : 1;
}

}  // namespace forced

// ============================================================
// Fractional fp16 zero points. AWQ/GPTQ-style exports store zero points as
// fp16 with a fractional part, while the sweep above draws integer ones,
// which the magic-bias dequant represents exactly. hip_matmul_nbits runs at
// decode and prefill row counts, and every fused WMMA config runs by index
// where the device allows it. Each result is held to a relative L2 error that
// fp16 rounding stays far below and a zero point rounded to an integer
// (~5e-2) exceeds.
// ============================================================
namespace frac_zp {

constexpr double kMaxRelL2 = 1e-2;

struct Buffers {
  void *A = nullptr, *B = nullptr, *S = nullptr, *Z = nullptr, *C = nullptr;
  Buffers(const CaseData& d, int M, int N) {
    HIP_CHECK(hipMalloc(&A, d.A16.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&B, d.Bpacked.size()));
    HIP_CHECK(hipMalloc(&S, d.scales.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&Z, d.zeros.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&C, static_cast<size_t>(M) * N * sizeof(__half)));
    HIP_CHECK(hipMemcpy(A, d.A16.data(), d.A16.size() * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(B, d.Bpacked.data(), d.Bpacked.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(S, d.scales.data(), d.scales.size() * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(Z, d.zeros.data(), d.zeros.size() * sizeof(__half), hipMemcpyHostToDevice));
    // 0xFFFF is an fp16 NaN: an output the kernel never writes fails.
    HIP_CHECK(hipMemset(C, 0xFF, static_cast<size_t>(M) * N * sizeof(__half)));
  }
  ~Buffers() { hipFree(A); hipFree(B); hipFree(S); hipFree(Z); hipFree(C); }
};

static bool check(const char* what, int M, int N, int K, int gs, int rc, const CaseData& d,
                  const void* dC) {
  double rel = 0.0;
  bool finite = true;
  if (rc == 0) {
    std::vector<__half> out(static_cast<size_t>(M) * N);
    HIP_CHECK(hipMemcpy(out.data(), dC, out.size() * sizeof(__half), hipMemcpyDeviceToHost));
    double ssd = 0.0, ssr = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
      const float g = half_to_float(out[i]);
      const float r = half_to_float(d.Cref16[i]);
      finite = finite && std::isfinite(g);
      ssd += static_cast<double>(g - r) * (g - r);
      ssr += static_cast<double>(r) * r;
    }
    rel = ssr > 0.0 ? std::sqrt(ssd / ssr) : std::sqrt(ssd);
  }
  const bool pass = rc == 0 && finite && rel < kMaxRelL2;
  std::printf("  frac-zp %s M=%d N=%d K=%d gs=%d  rc=%d  relL2=%.3e  %s\n", what, M, N, K, gs,
              rc, rel, pass ? "PASS" : "*** FAIL ***");
  return pass;
}

static int run() {
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  int cases = 0, fail = 0;
  unsigned seed = 9000u;

  constexpr int kK = 4096, kN = 1024;
  for (int gs : {32, 128, 256}) {
    for (int M : {1, 4, 16, 64, 160}) {
      CaseData d;
      genCase(M, kK, kN, gs, /*zero=*/true, /*fp32=*/false, seed++, d, /*frac_zp=*/true);
      Buffers b(d, M, kN);
      const int rc = hip_matmul_nbits(stream, b.A, b.B, b.S, b.Z, nullptr, b.C, M, kN, kK, 1, 4,
                                      gs, /*elem_size=*/2, /*zp_elem_size=*/2, nullptr, nullptr);
      HIP_CHECK(hipStreamSynchronize(stream));
      ++cases;
      if (!check("nbits", M, kN, kK, gs, rc, d, b.C)) ++fail;
    }
  }

  constexpr int kKc = 512;
  std::map<std::tuple<int, int, int>, CaseData> data;
  for (int cfg = 0; cfg < hip_matmul_nbits_u4_wmma_config_count(); ++cfg) {
    HipMatmulNBitsWmmaConfigDesc t{};
    if (hip_matmul_nbits_u4_wmma_config_desc(cfg, &t) != 0 || !t.fused) continue;
    const int M = 2 * t.bm, N = 2 * t.bn;
    for (int gs : {32, 128, 256}) {
      auto it = data.find(std::make_tuple(M, N, gs));
      if (it == data.end()) {
        it = data.emplace(std::make_tuple(M, N, gs), CaseData{}).first;
        genCase(M, kKc, N, gs, /*zero=*/true, /*fp32=*/false, seed++, it->second,
                /*frac_zp=*/true);
      }
      const CaseData& d = it->second;
      Buffers b(d, M, N);
      const int rc = hip_matmul_nbits_u4_wmma_run_config(stream, cfg, M, N, kKc, gs, b.A, kKc,
                                                         b.B, b.S, b.Z, b.C, N, 0);
      if (rc == -2) continue;  // device or shape not served by this entry
      HIP_CHECK(hipStreamSynchronize(stream));
      ++cases;
      char what[32];
      std::snprintf(what, sizeof(what), "cfg[%d]", cfg);
      if (!check(what, M, N, kKc, gs, rc, d, b.C)) ++fail;
    }
  }
  HIP_CHECK(hipStreamDestroy(stream));
  std::printf("\nFractional fp16 zero points: %d cases, %d failed\n", cases, fail);
  return fail == 0 ? 0 : 1;
}

}  // namespace frac_zp

// ============================================================
// Direct-B WMMA for a few rows (hip_matmul_nbits_wmma_smallm). Every config
// runs at the edges of its row tile (one row, a full tile, one row into the
// next); the built-in choice runs at every row count of the dispatch window,
// and hip_matmul_nbits must hand those rows to it. Zero points: none,
// fractional fp16, and packed uint4 as MatMulNBits stores them. Shapes cover a
// K that is not a multiple of the group (padded weight rows), a K long enough
// for several runs per wave, an N that ends inside a column tile, and a bias.
// Same relative L2 bound as frac_zp above.
// ============================================================
namespace smallm_dense {

enum Zp { kNone, kFp16, kU4 };

struct Shape {
  int K, N, gs;
};

static int runCase(hipStream_t stream, int M, const Shape& s, Zp zp, bool bias,
                   const std::vector<int>& cfgs, bool via_nbits, unsigned seed) {
  CaseData d;
  genCase(M, s.K, s.N, s.gs, zp != kNone, /*fp32=*/false, seed, d, zp == kFp16);
  const int ngk = (s.K + s.gs - 1) / s.gs;
  const int zrow = (ngk + 1) / 2;
  std::vector<uint8_t> z4, z8;
  if (zp == kU4) {
    z4.assign(static_cast<size_t>(s.N) * zrow, 0);
    z8.resize(d.zeros.size());
    for (int n = 0; n < s.N; ++n)
      for (int g = 0; g < ngk; ++g) {
        const int q = static_cast<int>(half_to_float(d.zeros[static_cast<size_t>(n) * ngk + g]));
        z4[static_cast<size_t>(n) * zrow + g / 2] |= static_cast<uint8_t>(q << ((g & 1) * 4));
        z8[static_cast<size_t>(n) * ngk + g] = static_cast<uint8_t>(q);
      }
  }
  std::vector<__half> hbias;
  std::vector<float> ref(d.Cref16.size());
  for (size_t i = 0; i < ref.size(); ++i) ref[i] = half_to_float(d.Cref16[i]);
  if (bias) {
    std::mt19937 rng(seed ^ 0x5bd1e995u);
    std::uniform_real_distribution<float> bd(-1.f, 1.f);
    hbias.resize(s.N);
    for (auto& b : hbias) b = float_to_half(bd(rng));
    for (int m = 0; m < M; ++m)
      for (int n = 0; n < s.N; ++n) ref[static_cast<size_t>(m) * s.N + n] += half_to_float(hbias[n]);
  }

  const size_t out_count = static_cast<size_t>(M) * s.N;
  void *dA, *dB, *dS, *dC, *dZ = nullptr, *dZ8 = nullptr, *dZ16 = nullptr, *dBias = nullptr;
  HIP_CHECK(hipMalloc(&dA, d.A16.size() * sizeof(__half)));
  HIP_CHECK(hipMalloc(&dB, d.Bpacked.size()));
  HIP_CHECK(hipMalloc(&dS, d.scales.size() * sizeof(__half)));
  HIP_CHECK(hipMalloc(&dC, out_count * sizeof(__half)));
  HIP_CHECK(hipMemcpy(dA, d.A16.data(), d.A16.size() * sizeof(__half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dB, d.Bpacked.data(), d.Bpacked.size(), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dS, d.scales.data(), d.scales.size() * sizeof(__half), hipMemcpyHostToDevice));
  if (zp == kFp16) {
    HIP_CHECK(hipMalloc(&dZ, d.zeros.size() * sizeof(__half)));
    HIP_CHECK(hipMemcpy(dZ, d.zeros.data(), d.zeros.size() * sizeof(__half), hipMemcpyHostToDevice));
  } else if (zp == kU4) {
    HIP_CHECK(hipMalloc(&dZ, z4.size()));
    HIP_CHECK(hipMalloc(&dZ8, z8.size()));
    HIP_CHECK(hipMemcpy(dZ, z4.data(), z4.size(), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dZ8, z8.data(), z8.size(), hipMemcpyHostToDevice));
    // The fp16 copy the runtime builds for the other M > 1 int4 paths.
    HIP_CHECK(hipMalloc(&dZ16, d.zeros.size() * sizeof(__half)));
    HIP_CHECK(hipMemcpy(dZ16, d.zeros.data(), d.zeros.size() * sizeof(__half),
                        hipMemcpyHostToDevice));
  }
  if (bias) {
    HIP_CHECK(hipMalloc(&dBias, hbias.size() * sizeof(__half)));
    HIP_CHECK(hipMemcpy(dBias, hbias.data(), hbias.size() * sizeof(__half), hipMemcpyHostToDevice));
  }

  int fail = 0;
  auto verify = [&](const char* what, int rc) {
    double ssd = 0.0, ssr = 0.0;
    bool finite = true;
    if (rc == 0) {
      std::vector<__half> out(out_count);
      HIP_CHECK(hipMemcpy(out.data(), dC, out_count * sizeof(__half), hipMemcpyDeviceToHost));
      for (size_t i = 0; i < out_count; ++i) {
        const float g = half_to_float(out[i]);
        finite = finite && std::isfinite(g);
        ssd += static_cast<double>(g - ref[i]) * (g - ref[i]);
        ssr += static_cast<double>(ref[i]) * ref[i];
      }
    }
    const double rel = ssr > 0.0 ? std::sqrt(ssd / ssr) : std::sqrt(ssd);
    const bool pass = rc == 0 && finite && rel < frac_zp::kMaxRelL2;
    if (!pass) ++fail;
    std::printf("  smallm %-8s M=%d N=%d K=%d gs=%d zp=%d bias=%d  rc=%d  relL2=%.3e  %s\n",
                what, M, s.N, s.K, s.gs, static_cast<int>(zp), bias, rc, rel,
                pass ? "PASS" : "*** FAIL ***");
  };
  for (int cfg : cfgs) {
    // 0xFFFF is an fp16 NaN: an output the kernel never writes fails.
    HIP_CHECK(hipMemset(dC, 0xFF, out_count * sizeof(__half)));
    const int rc = hip_matmul_nbits_wmma_smallm(stream, cfg, dA, dB, dS, dZ, zp == kU4, dBias, dC,
                                                M, s.N, s.K, s.gs);
    HIP_CHECK(hipStreamSynchronize(stream));
    char what[16];
    std::snprintf(what, sizeof(what), "cfg%d", cfg);
    verify(what, rc);
  }
  if (via_nbits) {
    HIP_CHECK(hipMemset(dC, 0xFF, out_count * sizeof(__half)));
    // Rows the direct-B kernel claims need no unpacked zero points; passing
    // none checks that hip_matmul_nbits does not ask for them.
    const bool claimed = hip_matmul_nbits_wmma_smallm_claims(M, s.N, s.K, 4, s.gs, 2) != 0;
    const int rc = hip_matmul_nbits(stream, dA, dB, dS, dZ, dBias, dC, M, s.N, s.K, 1, 4, s.gs,
                                    /*elem_size=*/2, zp == kU4 ? 1 : 2,
                                    claimed ? nullptr : dZ8, claimed ? nullptr : dZ16);
    HIP_CHECK(hipStreamSynchronize(stream));
    verify("nbits", rc);
  }
  hipFree(dA);
  hipFree(dB);
  hipFree(dS);
  hipFree(dC);
  if (dZ) hipFree(dZ);
  if (dZ8) hipFree(dZ8);
  if (dZ16) hipFree(dZ16);
  if (dBias) hipFree(dBias);
  return fail;
}

static int run() {
  if (hipdnn_device_is_wave64()) {
    std::printf("SKIP: hip_matmul_nbits_wmma_smallm needs wave32 WMMA\n");
    return 0;
  }
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  int cases = 0, fail = 0;
  unsigned seed = 12000u;
  auto count = [&](int f, size_t n) {
    cases += static_cast<int>(n);
    fail += f;
  };

  // The dispatch window and the shapes the kernel refuses, under the default
  // switches only: any of them set moves the window.
  bool default_env = true;
  for (const char* name : {"HIPDNN_EP_MATMUL_WMMA_SMALLM", "HIPDNN_EP_MATMUL_WMMA_SMALLM_MIN_M",
                           "HIPDNN_EP_MATMUL_WMMA_SMALLM_MAX_M", "HIPDNN_EP_MATMUL_WMMA_SMALLM_CFG",
                           "HIPDNN_MATMUL_NBITS_WMMA_CFG"}) {
    const char* v = std::getenv(name);
    default_env = default_env && !(v && v[0]);
  }
  if (default_env) {
    struct Claim {
      int64_t M, N, K, bits, gs, elem;
      int want;
      const char* what;
    };
    static const Claim kClaims[] = {
        {8, 4096, 4096, 4, 128, 2, 1, "first row of the window"},
        {15, 4096, 4096, 4, 128, 2, 1, "partial row tile"},
        {16, 4096, 4096, 4, 128, 2, 1, "last row of the window"},
        {7, 4096, 4096, 4, 128, 2, 0, "below the window"},
        {17, 4096, 4096, 4, 128, 2, 0, "above the window"},
        {1, 4096, 4096, 4, 128, 2, 0, "decode row"},
        {16, 4096, 4080, 4, 128, 2, 0, "K % 32 != 0"},
        {16, 4096, 4096, 4, 48, 2, 0, "block size not a power of two"},
        {16, 4096, 4096, 4, 16, 2, 0, "block size below 32"},
        {16, 4096, 4096, 8, 128, 2, 0, "8-bit weights"},
        {16, 4096, 4096, 4, 128, 4, 0, "fp32 activations"},
    };
    for (const Claim& c : kClaims) {
      const int got = hip_matmul_nbits_wmma_smallm_claims(c.M, c.N, c.K, c.bits, c.gs, c.elem);
      ++cases;
      if (got != c.want) ++fail;
      std::printf("  smallm claims M=%lld K=%lld bits=%lld gs=%lld elem=%lld (%s): %d  %s\n",
                  static_cast<long long>(c.M), static_cast<long long>(c.K),
                  static_cast<long long>(c.bits), static_cast<long long>(c.gs),
                  static_cast<long long>(c.elem), c.what, got,
                  got == c.want ? "PASS" : "*** FAIL ***");
    }
  } else {
    std::printf("SKIP: smallm claims checks need the default HIPDNN_EP_MATMUL_WMMA_SMALLM* and "
                "HIPDNN_MATMUL_NBITS_WMMA_CFG settings\n");
  }

  // Every config at the edges of its row tile, on a short and a long K; an
  // index past the table is refused.
  const int n_cfg = hip_matmul_nbits_wmma_smallm_config_count();
  std::vector<int> all;
  for (int c = 0; c < n_cfg; ++c) all.push_back(c);
  {
    const int rc = hip_matmul_nbits_wmma_smallm(stream, n_cfg, nullptr, nullptr, nullptr, nullptr,
                                                0, nullptr, nullptr, 16, 64, 4096, 128);
    ++cases;
    if (rc != -1) ++fail;
    std::printf("  smallm cfg%d (past the table): rc=%d  %s\n", n_cfg, rc,
                rc == -1 ? "PASS" : "*** FAIL ***");
  }
  for (int M : {1, 16, 17, 32}) {
    count(runCase(stream, M, {4096, 300, 128}, kFp16, false, all, false, seed++), all.size());
    count(runCase(stream, M, {19968, 64, 256}, kFp16, M == 17, all, false, seed++), all.size());
  }

  // The built-in choice and the hip_matmul_nbits dispatch across the window.
  // At 17..32 rows hip_matmul_nbits takes other kernels unless
  // HIPDNN_EP_MATMUL_WMMA_SMALLM_MAX_M raises the window; the result is held to
  // the same bound either way.
  static const Shape kShapes[] = {
      {4096, 1000, 32},    // N ends inside a column tile
      {2880, 512, 256},    // K % group != 0: padded weight rows, partial last group
      {6656, 2048, 256},   // a K between the short and the long configs
      {33280, 160, 256},   // several runs per wave, N not a multiple of 32
      {640, 96, 64},       // fewer chunks than one run of the default config
  };
  for (int M : {8, 15, 16, 24, 31}) {
    for (const Shape& s : kShapes)
      for (Zp zp : {kNone, kFp16, kU4})
        count(runCase(stream, M, s, zp, zp == kU4, {-1}, true, seed++), 2);
  }
  HIP_CHECK(hipStreamDestroy(stream));
  std::printf("\nDirect-B WMMA (smallm): %d checks, %d failed\n", cases, fail);
  return fail == 0 ? 0 : 1;
}

}  // namespace smallm_dense

// ============================================================
// W4A8 dp4a rows. The sweep above never takes hip_matmul_nbits_dp4a, which
// sends M > 1 rows to one of two kernels:
//   - 2..8 rows of K <= 512, and 5..8 rows of K <= 640: one thread per output
//     column (matmul_nbits_gemv_dp4a_smallk_kernel).
//   - everything else: the K-parallel kernel on row tiles of 2, 4 or 8 rows.
//     In lookup mode one tile holds all M rows up to 8. N = 1 is narrower
//     than every tile and gets the narrowest one of that height (Qwen3.8-
//     Flash-Next's shared_expert_gate, K = 2560, at the row counts of a
//     speculative-decoding verify call); N >= 15360 at 5..8 rows gets the
//     4-column tile of 8 rows. Above 8 rows there are two row tiles, and the
//     second one once read the first tile's activation rows (the EP sends
//     that many rows only when HIPDNN_EP_MATMUL_DP4A_MAX_M is raised). At
//     2..4 rows a block has one thread per 32-wide K chunk (128 threads from
//     K = 4096, 256 from 8192); other row counts and K keep 64.
// The shapes below sit on both sides of each of those boundaries. Each runs
// with every group size that divides K (32 takes the per-group activation
// quantizer, 64 and 128 the block one), with and without zero points, at
// every tier, against the CPU reference. Like the forced entries above, these
// are checked, not timed, and write no results.csv row.
// ============================================================
namespace dp4a_rows {

static int run() {
  static const sweep::Shape kShapes[] = {
      {2, 2560, 1},     // N = 1: the tile of 2 rows
      {4, 2560, 1},     // N = 1: the tile of 4 rows
      {5, 2560, 1},     // N = 1: the tile of 8 rows, 5 of them used
      {7, 2560, 1},     // N = 1: the tile of 8 rows, 7 of them used
      {2, 2560, 2560},  // one tile of 2 rows
      {4, 2560, 2560},  // one tile of 4 rows
      {7, 2560, 2560},  // one tile of 8 rows, 7 of them used
      {9, 2560, 2560},  // more rows than the tallest tile: two row tiles
      {2, 320, 10240},  // column per thread: the fewest rows
      {8, 320, 10240},  // column per thread: the most rows
      {3, 512, 1000},   // column per thread: the largest K below 5 rows, and
                        // an N that ends inside a 64-column block
      {4, 640, 2560},   // K = 640 below 5 rows: K-parallel
      {5, 640, 2560},   // K = 640 from 5 rows: column per thread
      {7, 768, 15360},  // N >= 15360 at 5..8 rows: the 4-column tile of 8 rows
      {2, 4096, 2048},  // K = 4096 at 2..4 rows: 128-thread blocks
      {5, 4096, 2048},  // K = 4096 from 5 rows: 64-thread blocks
      {4, 8192, 326},   // K = 8192 at 2..4 rows: 256-thread blocks, and an N
                        // that ends inside a 4-column tile
  };
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  int cases = 0, fail = 0;
  for (const sweep::Shape& s : kShapes) {
    for (int gs : sweep::kGsArray) {
      if (s.K % gs != 0) continue;  // K = 320 has no whole number of 128-groups
      for (bool zero : sweep::kZeroArray) {
        CaseData d;
        genCase(s.M, s.K, s.N, gs, zero, /*fp32=*/false,
                /*seed=*/9000u + static_cast<unsigned>(cases), d);
        const size_t groups = static_cast<size_t>(s.K / gs);
        const size_t out_count = static_cast<size_t>(s.M) * s.N;
        // The entry takes zero points as one uint8 per (column, group).
        std::vector<uint8_t> zeros(d.zeros.size());
        for (size_t i = 0; i < zeros.size(); ++i)
          zeros[i] = static_cast<uint8_t>(half_to_float(d.zeros[i]));
        void *dA = nullptr, *dB = nullptr, *dS = nullptr, *dZ = nullptr, *dC = nullptr;
        // The entry's scratch: quantized activations and their per-group scales.
        void *dQ = nullptr, *dQs = nullptr;
        HIP_CHECK(hipMalloc(&dA, d.A16.size() * sizeof(__half)));
        HIP_CHECK(hipMalloc(&dB, d.Bpacked.size()));
        HIP_CHECK(hipMalloc(&dS, d.scales.size() * sizeof(__half)));
        HIP_CHECK(hipMalloc(&dC, out_count * sizeof(__half)));
        HIP_CHECK(hipMalloc(&dQ, static_cast<size_t>(s.M) * s.K));
        HIP_CHECK(hipMalloc(&dQs, static_cast<size_t>(s.M) * groups * sizeof(float)));
        if (zero) HIP_CHECK(hipMalloc(&dZ, zeros.size()));
        HIP_CHECK(hipMemcpy(dA, d.A16.data(), d.A16.size() * sizeof(__half),
                            hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dB, d.Bpacked.data(), d.Bpacked.size(), hipMemcpyHostToDevice));
        HIP_CHECK(hipMemcpy(dS, d.scales.data(), d.scales.size() * sizeof(__half),
                            hipMemcpyHostToDevice));
        if (zero)
          HIP_CHECK(hipMemcpy(dZ, zeros.data(), zeros.size(), hipMemcpyHostToDevice));
        // 0xFFFF is an fp16 NaN: an output the kernel never writes fails.
        HIP_CHECK(hipMemset(dC, 0xFF, out_count * sizeof(__half)));
        const int rc = hip_matmul_nbits_dp4a(stream, dA, dB, dS, zero ? dZ : nullptr,
                                             nullptr, dC, s.M, s.N, s.K, gs, dQ, dQs);
        HIP_CHECK(hipStreamSynchronize(stream));
        int errors = 0;
        double ssd = 0.0, ssr = 0.0;
        if (rc == 0) {
          std::vector<__half> out(out_count);
          HIP_CHECK(hipMemcpy(out.data(), dC, out_count * sizeof(__half),
                              hipMemcpyDeviceToHost));
          for (size_t i = 0; i < out_count; ++i) {
            const float g = half_to_float(out[i]);
            const float r = half_to_float(d.Cref16[i]);
            const float diff = std::fabs(g - r);
            if (!(diff <= std::fabs(r) * 0.05f + 0.1f) || !std::isfinite(g)) ++errors;
            ssd += static_cast<double>(diff) * diff;
            ssr += static_cast<double>(r) * r;
          }
        }
        hipFree(dA);
        hipFree(dB);
        hipFree(dS);
        if (dZ) hipFree(dZ);
        hipFree(dC);
        hipFree(dQ);
        hipFree(dQs);
        const bool pass = rc == 0 && errors == 0;
        ++cases;
        if (!pass) ++fail;
        std::printf("  dp4a rows M=%d N=%d K=%d gs=%d zero=%d  rc=%d  relL2=%.3e  %s\n",
                    s.M, s.N, s.K, gs, zero, rc,
                    ssr > 0.0 ? std::sqrt(ssd / ssr) : std::sqrt(ssd),
                    pass ? "PASS" : "*** FAIL ***");
      }
    }
  }
  HIP_CHECK(hipStreamDestroy(stream));
  std::printf("\ndp4a rows: %d cases, %d failed\n", cases, fail);
  return fail == 0 ? 0 : 1;
}

}  // namespace dp4a_rows

// ============================================================
// Grouped dp4a GEMV (hip_matmul_nbits_dp4a_group, M = 1) and the kernels that
// hand it a ready int8 copy of its activation: hip_skip_rms_norm_quant and the
// two hyper-connection _quant entry points. Every tier runs all of it.
//
// A producer's copy and the group's own quantization of the same row give the
// same bytes, so a model run cannot show which one the group read. Here each
// copy is compared byte for byte with hip_matmul_nbits_quant_act_i8 on the
// producer's fp16 output, the producer's fp16 outputs with its plain entry
// point, and the group's result from a prefilled copy (quantize_a = 0) with
// its result from quantizing itself. Grouped outputs are checked against the
// CPU reference, and the 1024-thread post-mix norm, which serves up to 64
// (row, branch) pairs, against the 256-thread kernel at 68 pairs.
// ============================================================
namespace group {

using Bytes = std::vector<uint8_t>;
static int cases_run = 0, cases_failed = 0;

static void verdict(bool pass, const char* what) {
  ++cases_run;
  if (!pass) ++cases_failed;
  std::printf("  group %s  %s\n", what, pass ? "PASS" : "*** FAIL ***");
}

static void* upload(const void* src, size_t bytes) {
  void* p = nullptr;
  HIP_CHECK(hipMalloc(&p, bytes));
  HIP_CHECK(hipMemcpy(p, src, bytes, hipMemcpyHostToDevice));
  return p;
}
template <class T>
static void* upload(const std::vector<T>& v) {
  return upload(v.data(), v.size() * sizeof(T));
}
static void* alloc(size_t bytes) {
  void* p = nullptr;
  HIP_CHECK(hipMalloc(&p, bytes));
  HIP_CHECK(hipMemset(p, 0xA5, bytes));
  return p;
}
static Bytes download(const void* p, size_t bytes) {
  Bytes out(bytes);
  HIP_CHECK(hipDeviceSynchronize());
  HIP_CHECK(hipMemcpy(out.data(), p, bytes, hipMemcpyDeviceToHost));
  return out;
}
static std::vector<float> randFloat(size_t n, unsigned seed, float lo, float hi) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<float> v(n);
  for (auto& x : v) x = d(rng);
  return v;
}
static std::vector<__half> toHalf(const std::vector<float>& v) {
  std::vector<__half> h(v.size());
  for (size_t i = 0; i < v.size(); ++i) h[i] = __float2half(v[i]);
  return h;
}
static std::vector<__half> randHalf(size_t n, unsigned seed, float lo, float hi) {
  return toHalf(randFloat(n, seed, lo, hi));
}

// Distance in representable values between same-width IEEE bit patterns.
static int64_t ulps(uint32_t a, uint32_t b, int bits) {
  const uint32_t sign = 1u << (bits - 1);
  auto ord = [&](uint32_t x) {
    return (x & sign) ? -static_cast<int64_t>(x & (sign - 1)) : static_cast<int64_t>(x);
  };
  return std::llabs(ord(a) - ord(b));
}
static int64_t maxUlps(const Bytes& a, const Bytes& b, size_t elem) {
  int64_t worst = 0;
  for (size_t i = 0; i + elem <= a.size(); i += elem) {
    uint32_t x = 0, y = 0;
    std::memcpy(&x, &a[i], elem);
    std::memcpy(&y, &b[i], elem);
    worst = std::max(worst, ulps(x, y, static_cast<int>(8 * elem)));
  }
  return worst;
}

// hip_matmul_nbits_quant_act_i8 of fp16 device rows: the bytes a copy must
// match, int8 values followed by the per-group float scales.
static Bytes quantRef(const void* row, int64_t K, int64_t gs, int64_t rows = 1) {
  void* q = alloc(rows * K);
  void* s = alloc(rows * K / gs * sizeof(float));
  HIP_CHECK(static_cast<hipError_t>(
      hip_matmul_nbits_quant_act_i8(nullptr, row, rows, K, gs, q, s)));
  Bytes out = download(q, rows * K);
  const Bytes sb = download(s, rows * K / gs * sizeof(float));
  out.insert(out.end(), sb.begin(), sb.end());
  HIP_CHECK(hipFree(q));
  HIP_CHECK(hipFree(s));
  return out;
}
static Bytes copyBytes(const void* q, const void* s, int64_t K) {
  Bytes out = download(q, K);
  const Bytes sb = download(s, K / 32 * sizeof(float));
  out.insert(out.end(), sb.begin(), sb.end());
  return out;
}

// norm sizes: the row kernel's 256- and 512-thread forms, its widest row
// (8192), and the two-pass kernel past it. Input byte offsets: 0 keeps those,
// 4 forces the packed two-pass body, 2 the scalar norm plus the standalone
// quantizer. Rows: a decode row and the rows of a verify call.
static void skipRmsNorm() {
  unsigned seed = 9100;
  for (int64_t rows : {1, 3})
    for (int64_t n : {1024, 2560, 8192, 12288})
      for (int off : {0, 4, 2})
        for (int bias : {0, 1})
          for (int sum : {0, 1}) {
            const int64_t total = rows * n;
            const auto in = randHalf(total + 2, ++seed, -2.f, 2.f);
            const auto skip = randHalf(total, ++seed, -2.f, 2.f);
            const auto gamma = randHalf(n, ++seed, 0.5f, 1.5f);
            const auto b = randHalf(n, ++seed, -0.5f, 0.5f);
            void* dIn = upload(in);
            void* dSkip = upload(skip);
            void* dG = upload(gamma);
            void* dB = upload(b);
            const size_t bytes = total * sizeof(__half);
            void *outRef = alloc(bytes), *outQ = alloc(bytes);
            void *sumRef = alloc(bytes), *sumQ = alloc(bytes);
            void *q = alloc(total), *s = alloc(total / 32 * sizeof(float));
            const void* x = static_cast<char*>(dIn) + off;
            const int rc0 = hip_skip_rms_norm(nullptr, x, dSkip, dG, bias ? dB : nullptr,
                                              outRef, sum ? sumRef : nullptr, rows, n,
                                              1e-6f, HIP_DTYPE_FLOAT16);
            const int rc1 = hip_skip_rms_norm_quant(nullptr, x, dSkip, dG,
                                                    bias ? dB : nullptr, outQ,
                                                    sum ? sumQ : nullptr, rows, n, 1e-6f,
                                                    q, s);
            const bool pass = rc0 == 0 && rc1 == 0 &&
                              download(outRef, bytes) == download(outQ, bytes) &&
                              (!sum || download(sumRef, bytes) == download(sumQ, bytes)) &&
                              copyBytes(q, s, total) == quantRef(outQ, n, 32, rows);
            char what[128];
            std::snprintf(what, sizeof(what),
                          "skip_rms_norm_quant rows=%lld N=%lld off=%d bias=%d sum=%d rc=%d/%d",
                          (long long)rows, (long long)n, off, bias, sum, rc0, rc1);
            verdict(pass, what);
            for (void* p : {dIn, dSkip, dG, dB, outRef, outQ, sumRef, sumQ, q, s})
              HIP_CHECK(hipFree(p));
          }
}

static void preMix() {
  constexpr int64_t B = 4;
  unsigned seed = 9300;
  for (int64_t rows : {1, 3})
    for (int64_t H : {1024, 2560})
      for (int fg : {0, 1})
        for (int sig : {0, 1}) {
          void* dS = upload(randHalf(rows * B * H, ++seed, -2.f, 2.f));
          void* dG = upload(randHalf(rows * (fg ? B * H : B), ++seed, -2.f, 2.f));
          const int64_t total = rows * H;
          const size_t bytes = total * sizeof(__half);
          void *outRef = alloc(bytes), *outQ = alloc(bytes);
          void *q = alloc(total), *s = alloc(total / 32 * sizeof(float));
          const int rc0 = hip_hyper_connection_pre_mix(nullptr, dS, dG, outRef, rows, B, H,
                                                       fg, sig, 0.25f, HIP_DTYPE_FLOAT16);
          const int rc1 = hip_hyper_connection_pre_mix_quant(nullptr, dS, dG, outQ, rows, B,
                                                             H, fg, sig, 0.25f, q, s);
          const bool pass = rc0 == 0 && rc1 == 0 &&
                            download(outRef, bytes) == download(outQ, bytes) &&
                            copyBytes(q, s, total) == quantRef(outQ, H, 32, rows);
          char what[128];
          std::snprintf(what, sizeof(what),
                        "hc_pre_mix_quant rows=%lld H=%lld feature_gate=%d sigmoid=%d rc=%d/%d",
                        (long long)rows, (long long)H, fg, sig, rc0, rc1);
          verdict(pass, what);
          for (void* p : {dS, dG, outRef, outQ, q, s}) HIP_CHECK(hipFree(p));
        }
}

// hip_hyper_connection_up_pre_mix at 1..4 rows against hip_swish,
// hip_matmul_nbits_m1_smallk and hip_hyper_connection_pre_mix(_quant) run in
// turn on each row: output and quantized copy byte for byte. K 32 and 512 are
// the ends of the served range, 512 with 4 branches the largest block, and K
// 32 with 4 branches a block with fewer threads than GEMV columns.
static void upPreMix() {
  struct Shape { int64_t K, B, H, bs; };
  const Shape shapes[] = {{320, 4, 2560, 32}, {32, 4, 64, 32}, {512, 4, 96, 32},
                          {320, 2, 64, 64}, {256, 3, 64, 128}};
  unsigned seed = 9500;
  for (int64_t rows : {1, 2, 3, 4})
    for (const Shape& sh : shapes)
      for (double siluScale : {1.0, 2.0})
        for (int bias : {0, 1})
          for (int sig : {0, 1})
            for (int quant : {0, 1}) {
              const int64_t K = sh.K, B = sh.B, H = sh.H, N = B * H;
              const int64_t kb = K / sh.bs;
              std::mt19937 rng(++seed);
              std::vector<uint8_t> w(N * K / 2);
              for (auto& v : w) v = static_cast<uint8_t>(rng());
              void* dX = upload(randHalf(rows * K, ++seed, -3.f, 3.f));
              void* dW = upload(w);
              void* dSc = upload(randHalf(N * kb, ++seed, -0.05f, 0.05f));
              void* dBias = upload(randHalf(N, ++seed, -1.f, 1.f));
              void* dS = upload(randHalf(rows * N, ++seed, -2.f, 2.f));
              void* silu = alloc(K * sizeof(__half));
              void* gate = alloc(N * sizeof(__half));
              const size_t bytes = rows * H * sizeof(__half);
              void *outRef = alloc(bytes), *outF = alloc(bytes);
              void *qRef = alloc(rows * H), *sRef = alloc(rows * H / 32 * sizeof(float));
              void *qF = alloc(rows * H), *sF = alloc(rows * H / 32 * sizeof(float));
              const void* b = bias ? dBias : nullptr;
              int rc0 = 0;
              for (int64_t r = 0; r < rows && rc0 == 0; ++r) {
                const char* x = static_cast<const char*>(dX) + r * K * sizeof(__half);
                const char* st = static_cast<const char*>(dS) + r * N * sizeof(__half);
                char* o = static_cast<char*>(outRef) + r * H * sizeof(__half);
                rc0 = hip_swish(nullptr, x, silu, K, HIP_DTYPE_FLOAT16, 1.0, siluScale);
                if (rc0 == 0)
                  rc0 = hip_matmul_nbits_m1_smallk(nullptr, silu, dW, dSc, nullptr, b, gate,
                                                   N, K, sh.bs);
                if (rc0 == 0)
                  rc0 = quant ? hip_hyper_connection_pre_mix_quant(
                                    nullptr, st, gate, o, 1, B, H, 1, sig, 0.5f,
                                    static_cast<char*>(qRef) + r * H,
                                    static_cast<char*>(sRef) + r * H / 32 * sizeof(float))
                              : hip_hyper_connection_pre_mix(nullptr, st, gate, o, 1, B, H,
                                                             1, sig, 0.5f,
                                                             HIP_DTYPE_FLOAT16);
              }
              const int rc1 = hip_hyper_connection_up_pre_mix(
                  nullptr, dX, dW, dSc, b, dS, outF, quant ? qF : nullptr,
                  quant ? sF : nullptr, rows, K, B, H, sh.bs, 1.0, siluScale, sig, 0.5f);
              const bool pass =
                  rc0 == 0 && rc1 == 0 && download(outRef, bytes) == download(outF, bytes) &&
                  (!quant || copyBytes(qRef, sRef, rows * H) == copyBytes(qF, sF, rows * H));
              char what[160];
              std::snprintf(what, sizeof(what),
                            "hc_up_pre_mix rows=%lld K=%lld B=%lld H=%lld bs=%lld scale=%.0f "
                            "bias=%d sigmoid=%d quant=%d rc=%d/%d",
                            (long long)rows, (long long)K, (long long)B, (long long)H,
                            (long long)sh.bs, siluScale, bias, sig, quant, rc0, rc1);
              verdict(pass, what);
              for (void* p : {dX, dW, dSc, dBias, dS, silu, gate, outRef, outF, qRef, sRef,
                              qF, sF})
                HIP_CHECK(hipFree(p));
            }
  // Shapes the kernel declines. K 96 with block_size 64 pads each column's
  // packed row past K / 2 bytes.
  struct Bad { int64_t rows, K, B, H, bs; };
  const Bad bad[] = {{1, 48, 4, 64, 32},  {1, 544, 1, 64, 32}, {1, 512, 5, 64, 32},
                     {1, 320, 4, 48, 32}, {1, 320, 4, 64, 16}, {0, 320, 4, 64, 32},
                     {5, 320, 4, 64, 32}, {1, 96, 4, 64, 64}};
  void* dummy = reinterpret_cast<void*>(16);
  for (const Bad& sh : bad) {
    const int rc = hip_hyper_connection_up_pre_mix(nullptr, dummy, dummy, dummy, nullptr,
                                                   dummy, dummy, nullptr, nullptr, sh.rows,
                                                   sh.K, sh.B, sh.H, sh.bs, 1.0, 1.0, 1, 0.5f);
    char what[128];
    std::snprintf(what, sizeof(what),
                  "hc_up_pre_mix refuses rows=%lld K=%lld B=%lld H=%lld bs=%lld",
                  (long long)sh.rows, (long long)sh.K, (long long)sh.B, (long long)sh.H,
                  (long long)sh.bs);
    verdict(rc == hipErrorInvalidValue, what);
  }
  const int rc_smallk =
      hip_matmul_nbits_m1_smallk(nullptr, dummy, dummy, dummy, nullptr, nullptr, dummy, 64, 96, 64);
  verdict(rc_smallk == hipErrorInvalidValue || rc_smallk == hipErrorNotSupported,
          "m1_smallk refuses K=96 bs=64");
}

struct PostMixInputs {
  void *streams, *block, *gate, *mix, *scale;
  void free() {
    for (void* p : {streams, block, gate, mix, scale})
      if (p) HIP_CHECK(hipFree(p));
  }
};
static PostMixInputs postMixInputs(int64_t rows, int64_t B, int64_t H, bool fp32,
                                   bool mix, bool fg, unsigned seed) {
  auto up = [&](size_t n, float lo, float hi) {
    const auto v = randFloat(n, ++seed, lo, hi);
    return fp32 ? upload(v) : upload(toHalf(v));
  };
  PostMixInputs in{};
  in.streams = up(rows * B * H, -2.f, 2.f);
  in.block = up(rows * H, -2.f, 2.f);
  in.gate = up(fg ? rows * B * H : rows * B, -2.f, 2.f);
  in.mix = mix ? up(rows * B * B, -0.5f, 0.5f) : nullptr;
  in.scale = up(B * H, 0.5f, 1.5f);
  return in;
}

// hidden 1000 starts every branch off a 32-group boundary (plain kernel plus
// standalone quantizer); 1024..4096 take the 1024-thread kernel at 4 pairs,
// 5120 the 256-thread one.
static void postMixNormQuant() {
  constexpr int64_t B = 4;
  unsigned seed = 9500;
  for (int64_t rows : {1, 3})
    for (int64_t H : {1000, 1024, 2560, 4096, 5120})
      for (int mix : {0, 1})
        for (int fg : {0, 1})
          for (int act : {0, 1}) {
            PostMixInputs in = postMixInputs(rows, B, H, false, mix, fg, seed += 8);
            const int64_t K = B * H;
            const size_t bytes = rows * K * sizeof(__half);
            void *resRef = alloc(bytes), *resQ = alloc(bytes);
            void *normRef = alloc(bytes), *normQ = alloc(bytes);
            void *q = alloc(rows * K), *s = alloc(rows * K / 32 * sizeof(float));
            const int rc0 = hip_hyper_connection_post_mix_norm(
                nullptr, in.streams, in.block, in.gate, in.mix, in.scale, resRef, normRef,
                rows, B, H, fg, act, 1e-6f, HIP_DTYPE_FLOAT16);
            const int rc1 = hip_hyper_connection_post_mix_norm_quant(
                nullptr, in.streams, in.block, in.gate, in.mix, in.scale, resQ, normQ, rows,
                B, H, fg, act, 1e-6f, q, s);
            // At H=5120 the wide kernel declines. The unquantized branch-gated
            // case uses the row kernel, whose reduction order differs from the
            // 256-thread quantized path.
            const int64_t norm_bound = H == 5120 && !mix && !fg ? 1 : 0;
            const int64_t norm_ulps =
                maxUlps(download(normRef, bytes), download(normQ, bytes), sizeof(__half));
            const bool pass = rc0 == 0 && rc1 == 0 &&
                              download(resRef, bytes) == download(resQ, bytes) &&
                              norm_ulps <= norm_bound &&
                              copyBytes(q, s, rows * K) == quantRef(normQ, K, 32, rows);
            char what[160];
            std::snprintf(what, sizeof(what),
                          "hc_post_mix_norm_quant rows=%lld H=%lld stream_mix=%d "
                          "feature_gate=%d gate_act=%d rc=%d/%d norm=%lld ulp (<= %lld)",
                          (long long)rows, (long long)H, mix, fg, act, rc0, rc1,
                          (long long)norm_ulps, (long long)norm_bound);
            verdict(pass, what);
            for (void* p : {resRef, resQ, normRef, normQ, q, s}) HIP_CHECK(hipFree(p));
            in.free();
          }
}

// The two post-mix norm kernels reduce the sum of squares in different orders.
// residual must match exactly; normed within kMaxUlps of the output dtype.
static void postMixNormRowCounts() {
  constexpr int64_t B = 4, kRows = 17;
  for (int fp32 : {0, 1})
    for (int64_t H : {1024, 2560, 4096})
      for (int variant : {0, 1}) {
        const bool mix = variant == 0, fg = variant == 1;
        PostMixInputs in =
            postMixInputs(kRows, B, H, fp32, mix, fg, 9700u + 16u * variant);
        const size_t elem = fp32 ? 4 : 2;
        const int dt = fp32 ? HIP_DTYPE_FLOAT32 : HIP_DTYPE_FLOAT16;
        auto run = [&](int64_t rows, Bytes& res, Bytes& norm) {
          const size_t bytes = rows * B * H * elem;
          void *r = alloc(bytes), *n = alloc(bytes);
          const int rc = hip_hyper_connection_post_mix_norm(
              nullptr, in.streams, in.block, in.gate, in.mix, in.scale, r, n, rows, B, H,
              fg, /*gate_activation=*/mix, 1e-6f, dt);
          res = download(r, bytes);
          norm = download(n, bytes);
          HIP_CHECK(hipFree(r));
          HIP_CHECK(hipFree(n));
          return rc;
        };
        Bytes res256, norm256;
        const int rc256 = run(kRows, res256, norm256);
        for (int64_t rows : {1, 7, 16}) {
          Bytes res, norm;
          const int rc = run(rows, res, norm);
          const size_t bytes = rows * B * H * elem;
          const bool res_same = std::equal(res.begin(), res.end(), res256.begin());
          const int64_t worst =
              maxUlps(norm, Bytes(norm256.begin(), norm256.begin() + bytes), elem);
          const int64_t bound = fp32 ? 8 : 1;
          char what[160];
          std::snprintf(what, sizeof(what),
                        "hc_post_mix_norm %s H=%lld %s rows %lld vs %lld: residual %s, "
                        "normed max %lld ulp (<= %lld)",
                        fp32 ? "fp32" : "fp16", (long long)H,
                        mix ? "stream_mix" : "feature_gate", (long long)rows,
                        (long long)kRows, res_same ? "equal" : "DIFFERS", (long long)worst,
                        (long long)bound);
          verdict(rc256 == 0 && rc == 0 && res_same && worst <= bound, what);
        }
        in.free();
      }
}

static float siluMulRef(float gate, float up) {
  const float s = __half2float(__float2half(1.0f / (1.0f + std::exp(-gate))));
  const float gs = __half2float(__float2half(gate * s));
  return __half2float(__float2half(gs * up));
}

// One element per thread over a length that is not a multiple of the block;
// the in-place form (out == gate) must give the same bytes.
static void siluMul() {
  constexpr int64_t n = 4099;
  const auto gate = randHalf(n, 9900, -8.f, 8.f);
  const auto up = randHalf(n, 9901, -4.f, 4.f);
  void* dG = upload(gate);
  void* dU = upload(up);
  void* out = alloc(n * sizeof(__half));
  const int rc0 = hip_matmul_nbits_silu_mul(nullptr, dG, dU, out, n);
  const Bytes sep = download(out, n * sizeof(__half));
  const int rc1 = hip_matmul_nbits_silu_mul(nullptr, dG, dU, dG, n);
  const Bytes inplace = download(dG, n * sizeof(__half));
  std::vector<__half> ref(n);
  for (int64_t i = 0; i < n; ++i)
    ref[i] = __float2half(siluMulRef(__half2float(gate[i]), __half2float(up[i])));
  const Bytes refb(reinterpret_cast<const uint8_t*>(ref.data()),
                   reinterpret_cast<const uint8_t*>(ref.data()) + n * sizeof(__half));
  // The device expf may differ from the host's in its last fp32 bit.
  const int64_t worst = maxUlps(sep, refb, 2);
  char what[128];
  std::snprintf(what, sizeof(what),
                "silu_mul n=%lld in-place %s, max %lld ulp vs CPU (<= 1) rc=%d/%d",
                (long long)n, sep == inplace ? "equal" : "DIFFERS", (long long)worst, rc0,
                rc1);
  verdict(rc0 == 0 && rc1 == 0 && sep == inplace && worst <= 1, what);
  for (void* p : {dG, dU, out}) HIP_CHECK(hipFree(p));
}

struct Segment {
  int N;
  std::vector<uint8_t> B, zp;
  std::vector<__half> scales;
  std::vector<float> ref;  // A @ W^T in fp32
};

// Weights in the MatMulNBits layout (low nibble first), fp16 scales, and when
// `zero` unpacked uint8 zero points in [7, 9]; otherwise the implied 8.
static Segment makeSegment(int N, int K, int gs, bool zero, unsigned seed,
                           const std::vector<__half>& A) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> q(0, 15), z(7, 9);
  std::uniform_real_distribution<float> sc(0.01f, 0.05f);
  const int groups = K / gs;
  Segment s{N, std::vector<uint8_t>(static_cast<size_t>(N) * K / 2), {}, {}, {}};
  std::vector<uint8_t> w(static_cast<size_t>(N) * K);
  for (auto& v : w) v = static_cast<uint8_t>(q(rng));
  for (size_t i = 0; i < s.B.size(); ++i)
    s.B[i] = static_cast<uint8_t>(w[2 * i] | (w[2 * i + 1] << 4));
  s.scales.resize(static_cast<size_t>(N) * groups);
  for (auto& v : s.scales) v = __float2half(sc(rng));
  if (zero) {
    s.zp.resize(static_cast<size_t>(N) * groups);
    for (auto& v : s.zp) v = static_cast<uint8_t>(z(rng));
  }
  s.ref.assign(N, 0.f);
  for (int n = 0; n < N; ++n) {
    float acc = 0.f;
    for (int k = 0; k < K; ++k) {
      const size_t g = static_cast<size_t>(n) * groups + k / gs;
      const float zp = zero ? static_cast<float>(s.zp[g]) : 8.f;
      acc += __half2float(A[k]) * (w[static_cast<size_t>(n) * K + k] - zp) *
             __half2float(s.scales[g]);
    }
    s.ref[n] = acc;
  }
  return s;
}

// Runs one group with quantize_a = 1, then from a copy hip_matmul_nbits_quant_act_i8
// prefilled (or `copy_q` / `copy_s` when given) with quantize_a = 0. Returns
// both outputs, segment after segment, as bytes.
struct GroupRun {
  int rc_self = -1, rc_copy = -1;
  Bytes self, copy;
};
// `scale_offset` bytes shift every segment's scales off their allocation's
// alignment.
static GroupRun runGroup(const void* dA, const std::vector<Segment>& segs, int K, int gs,
                         int epi, const void* copy_q = nullptr,
                         const void* copy_s = nullptr, int scale_offset = 0) {
  const int nseg = static_cast<int>(segs.size());
  const void* B[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
  const void* S[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
  const void* Z[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
  void* O[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
  void* S_alloc[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
  int64_t N[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
  const int outs = epi == HIP_MATMUL_GROUP_EPI_SILU_MUL ? 1 : nseg;
  for (int i = 0; i < nseg; ++i) {
    B[i] = upload(segs[i].B);
    const size_t sbytes = segs[i].scales.size() * sizeof(__half);
    S_alloc[i] = alloc(sbytes + scale_offset);
    S[i] = static_cast<char*>(S_alloc[i]) + scale_offset;
    HIP_CHECK(hipMemcpy(const_cast<void*>(S[i]), segs[i].scales.data(), sbytes,
                        hipMemcpyHostToDevice));
    Z[i] = segs[i].zp.empty() ? nullptr : upload(segs[i].zp);
    O[i] = i < outs ? alloc(segs[i].N * sizeof(__half)) : nullptr;
    N[i] = segs[i].N;
  }
  const bool zero = Z[0] != nullptr;
  void *q = alloc(K), *s = alloc(K / gs * sizeof(float));
  auto outputs = [&] {
    Bytes all;
    for (int i = 0; i < outs; ++i) {
      const Bytes b = download(O[i], segs[i].N * sizeof(__half));
      all.insert(all.end(), b.begin(), b.end());
      HIP_CHECK(hipMemset(O[i], 0xFF, segs[i].N * sizeof(__half)));
    }
    return all;
  };
  GroupRun r;
  r.rc_self = hip_matmul_nbits_dp4a_group(nullptr, dA, nseg, B, S, zero ? Z : nullptr, O, N,
                                          K, gs, epi, 1, q, s);
  r.self = outputs();
  HIP_CHECK(hipMemset(q, 0, K));
  HIP_CHECK(hipMemset(s, 0, K / gs * sizeof(float)));
  if (copy_q) {
    HIP_CHECK(hipMemcpy(q, copy_q, K, hipMemcpyDeviceToDevice));
    HIP_CHECK(hipMemcpy(s, copy_s, K / gs * sizeof(float), hipMemcpyDeviceToDevice));
  } else {
    HIP_CHECK(static_cast<hipError_t>(hip_matmul_nbits_quant_act_i8(nullptr, dA, 1, K, gs, q, s)));
  }
  r.rc_copy = hip_matmul_nbits_dp4a_group(nullptr, dA, nseg, B, S, zero ? Z : nullptr, O, N,
                                          K, gs, epi, 0, q, s);
  r.copy = outputs();
  for (int i = 0; i < nseg; ++i) {
    HIP_CHECK(hipFree(const_cast<void*>(B[i])));
    HIP_CHECK(hipFree(S_alloc[i]));
    if (Z[i]) HIP_CHECK(hipFree(const_cast<void*>(Z[i])));
    if (O[i]) HIP_CHECK(hipFree(O[i]));
  }
  HIP_CHECK(hipFree(q));
  HIP_CHECK(hipFree(s));
  return r;
}

static int refErrors(const Bytes& got, const std::vector<Segment>& segs, int epi,
                     double& rel_l2) {
  // A projection's tolerance is the sweep's 5% + 0.1. Through silu(gate) * up
  // each one's error is scaled by the other factor (silu' <= 1.1), plus the
  // epilogue's own fp16 roundings.
  auto tol = [](float x) { return std::fabs(x) * 0.05f + 0.1f; };
  std::vector<float> ref, bound;
  if (epi == HIP_MATMUL_GROUP_EPI_SILU_MUL) {
    for (int n = 0; n < segs[0].N; ++n) {
      const float gate = segs[0].ref[n], up = segs[1].ref[n];
      const float r = siluMulRef(__half2float(__float2half(gate)),
                                 __half2float(__float2half(up)));
      const float silu = gate / (1.0f + std::exp(-gate));
      ref.push_back(r);
      bound.push_back(std::fabs(silu) * tol(up) + 1.1f * (std::fabs(up) + tol(up)) * tol(gate) +
                      std::fabs(r) * 0.01f + 1e-3f);
    }
  } else {
    for (const auto& s : segs) ref.insert(ref.end(), s.ref.begin(), s.ref.end());
    for (float r : ref) bound.push_back(tol(r));
  }
  int errors = 0;
  double ssd = 0.0, ssr = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    __half h;
    std::memcpy(&h, &got[2 * i], 2);
    const float g = __half2float(h), r = ref[i], d = std::fabs(g - r);
    if (!(d <= bound[i]) && errors++ == 0) {
      std::printf("    first mismatch [%zu]: got %g ref %g", i, g, r);
      if (epi == HIP_MATMUL_GROUP_EPI_SILU_MUL)
        std::printf(" (gate %g up %g)", segs[0].ref[i], segs[1].ref[i]);
      std::printf("\n");
    }
    ssd += double(d) * d;
    ssr += double(r) * r;
  }
  rel_l2 = ssr > 0.0 ? std::sqrt(ssd / ssr) : std::sqrt(ssd);
  return errors;
}

// Segment widths include ones that end mid-tile and a 4-segment group;
// SiLU pairs are gate and up of equal width. Concat groups at K 2048/4096/8192
// and gs 32 take the one-wave-per-row kernel (runs of 2, 4 and 8 blocks per
// lane, one of them with a single-row segment); gs 128, the SiLU pair at
// K 2048 and scales off their 4-byte alignment keep the tile kernel.
static void dp4aGroup() {
  struct Shape { int epi, K; std::vector<int> N; int scale_offset; };
  const Shape shapes[] = {
      {HIP_MATMUL_GROUP_EPI_CONCAT, 1024, {1024}, 0},
      {HIP_MATMUL_GROUP_EPI_CONCAT, 1024, {512, 128, 128}, 0},
      {HIP_MATMUL_GROUP_EPI_CONCAT, 2560, {640, 640}, 0},
      {HIP_MATMUL_GROUP_EPI_CONCAT, 1024, {512, 136, 136, 264}, 0},
      {HIP_MATMUL_GROUP_EPI_CONCAT, 2048, {256, 512, 512, 1}, 0},
      {HIP_MATMUL_GROUP_EPI_CONCAT, 2048, {5120, 640, 4096}, 0},
      {HIP_MATMUL_GROUP_EPI_CONCAT, 4096, {300, 5}, 0},
      {HIP_MATMUL_GROUP_EPI_CONCAT, 8192, {256, 4}, 0},
      {HIP_MATMUL_GROUP_EPI_CONCAT, 2048, {256, 512, 512, 1}, 2},
      {HIP_MATMUL_GROUP_EPI_SILU_MUL, 1024, {640, 640}, 0},
      {HIP_MATMUL_GROUP_EPI_SILU_MUL, 2560, {1368, 1368}, 0},
      {HIP_MATMUL_GROUP_EPI_SILU_MUL, 2048, {512, 512}, 0},
  };
  unsigned seed = 10000;
  for (const auto& sh : shapes)
    for (int gs : {32, 128})
      for (bool zero : {false, true}) {
        const auto A = randHalf(sh.K, ++seed, -0.5f, 0.5f);
        std::vector<Segment> segs;
        for (int n : sh.N) segs.push_back(makeSegment(n, sh.K, gs, zero, ++seed, A));
        void* dA = upload(A);
        const GroupRun r =
            runGroup(dA, segs, sh.K, gs, sh.epi, nullptr, nullptr, sh.scale_offset);
        double rel_l2 = 0.0;
        const int errors = r.rc_self == 0 ? refErrors(r.self, segs, sh.epi, rel_l2) : -1;
        std::string widths;
        for (int n : sh.N) widths += (widths.empty() ? "" : "+") + std::to_string(n);
        char what[192];
        std::snprintf(what, sizeof(what),
                      "dp4a_group %s N=%s K=%d gs=%d zp=%d scale_off=%d rc=%d/%d "
                      "relL2=%.3e copy %s",
                      sh.epi == HIP_MATMUL_GROUP_EPI_SILU_MUL ? "silu_mul" : "concat",
                      widths.c_str(), sh.K, gs, zero, sh.scale_offset, r.rc_self,
                      r.rc_copy, rel_l2, r.self == r.copy ? "equal" : "DIFFERS");
        verdict(r.rc_self == 0 && r.rc_copy == 0 && errors == 0 && rel_l2 < 2e-2 &&
                    r.self == r.copy,
                what);
        HIP_CHECK(hipFree(dA));
      }

  // A producer's copy fed to the group: the norm's output row is A.
  for (int epi : {HIP_MATMUL_GROUP_EPI_CONCAT, HIP_MATMUL_GROUP_EPI_SILU_MUL}) {
    constexpr int K = 2560;
    void* dIn = upload(randHalf(K, ++seed, -2.f, 2.f));
    void* dSkip = upload(randHalf(K, ++seed, -2.f, 2.f));
    void* dG = upload(randHalf(K, ++seed, 0.5f, 1.5f));
    void* dA = alloc(K * sizeof(__half));
    void *q = alloc(K), *s = alloc(K / 32 * sizeof(float));
    const int rc = hip_skip_rms_norm_quant(nullptr, dIn, dSkip, dG, nullptr, dA, nullptr, 1,
                                           K, 1e-6f, q, s);
    const Bytes a = download(dA, K * sizeof(__half));
    std::vector<__half> A(K);
    std::memcpy(A.data(), a.data(), a.size());
    std::vector<Segment> segs;
    for (int n : {768, 768}) segs.push_back(makeSegment(n, K, 32, false, ++seed, A));
    const GroupRun r = runGroup(dA, segs, K, 32, epi, q, s);
    char what[160];
    std::snprintf(what, sizeof(what),
                  "dp4a_group %s from skip_rms_norm_quant copy K=%d rc=%d/%d/%d copy %s",
                  epi == HIP_MATMUL_GROUP_EPI_SILU_MUL ? "silu_mul" : "concat", K, rc,
                  r.rc_self, r.rc_copy, r.self == r.copy ? "equal" : "DIFFERS");
    verdict(rc == 0 && r.rc_self == 0 && r.rc_copy == 0 && r.self == r.copy, what);
    for (void* p : {dIn, dSkip, dG, dA, q, s}) HIP_CHECK(hipFree(p));
  }

  // Groups the kernel cannot serve are refused, not run.
  {
    const void* B[2] = {};
    void* O[2] = {};
    struct Bad { const char* why; int nseg; int64_t N0, N1, K, gs; int epi; };
    const Bad bad[] = {
        {"silu_mul unequal N", 2, 640, 512, 1024, 32, HIP_MATMUL_GROUP_EPI_SILU_MUL},
        {"block_size 48", 1, 640, 0, 960, 48, HIP_MATMUL_GROUP_EPI_CONCAT},
        {"K not a multiple of block_size", 1, 640, 0, 1056, 64, HIP_MATMUL_GROUP_EPI_CONCAT},
        {"5 segments", 5, 640, 640, 1024, 32, HIP_MATMUL_GROUP_EPI_CONCAT},
    };
    for (const auto& c : bad) {
      const int64_t N[2] = {c.N0, c.N1};
      const int rc = hip_matmul_nbits_dp4a_group(nullptr, nullptr, c.nseg, B, B, nullptr, O, N,
                                                 c.K, c.gs, c.epi, 0, nullptr, nullptr);
      char what[128];
      std::snprintf(what, sizeof(what), "dp4a_group refuses %s rc=%d", c.why, rc);
      verdict(rc == hipErrorInvalidValue, what);
    }
  }

  // FP16 fractional zero-point dp4a entries: single, group (M=1), and group_rows (M=3).
  {
    struct F16Seg {
      int N;
      std::vector<uint8_t> B;
      std::vector<__half> scales, zp;
    };
    auto makeF16Seg = [](int N, int K, int gs, unsigned s) {
      std::mt19937 rng(s);
      std::uniform_int_distribution<int> q(0, 15);
      std::uniform_real_distribution<float> sc(0.01f, 0.05f), zp_dist(5.25f, 10.75f);
      const int groups = K / gs;
      F16Seg seg{N, std::vector<uint8_t>(static_cast<size_t>(N) * K / 2),
                 std::vector<__half>(static_cast<size_t>(N) * groups),
                 std::vector<__half>(static_cast<size_t>(N) * groups)};
      std::vector<uint8_t> w(static_cast<size_t>(N) * K);
      for (auto& v : w) v = static_cast<uint8_t>(q(rng));
      for (size_t i = 0; i < seg.B.size(); ++i)
        seg.B[i] = static_cast<uint8_t>(w[2 * i] | (w[2 * i + 1] << 4));
      for (auto& v : seg.scales) v = __float2half(sc(rng));
      for (auto& v : seg.zp) v = __float2half(zp_dist(rng));
      return seg;
    };
    auto f16SegRef = [](const F16Seg& s, int K, int gs, const __half* a) {
      const int groups = K / gs;
      std::vector<float> ref(s.N, 0.f);
      for (int n = 0; n < s.N; ++n) {
        float acc = 0.f;
        for (int g = 0; g < groups; ++g) {
          const size_t gi = static_cast<size_t>(n) * groups + g;
          const float scale = __half2float(s.scales[gi]);
          const float zp = __half2float(s.zp[gi]);
          for (int k = g * gs; k < (g + 1) * gs; ++k) {
            const uint8_t byte = s.B[static_cast<size_t>(n) * (K / 2) + k / 2];
            const int w = (k & 1) ? (byte >> 4) : (byte & 15);
            acc += __half2float(a[k]) * (w - zp) * scale;
          }
        }
        ref[n] = acc;
      }
      return ref;
    };
    auto relL2 = [](const Bytes& got, const std::vector<float>& ref) {
      double ssd = 0.0, ssr = 0.0;
      for (size_t i = 0; i < ref.size(); ++i) {
        __half h;
        std::memcpy(&h, &got[2 * i], 2);
        const float g = __half2float(h);
        if (!std::isfinite(g)) return 1.0;
        const double d = double(g) - double(ref[i]);
        ssd += d * d;
        ssr += double(ref[i]) * ref[i];
      }
      return ssr > 0.0 ? std::sqrt(ssd / ssr) : std::sqrt(ssd);
    };

    for (int gs : {32, 128, 256}) {
      const int K = 1024;
      // Single-op hip_matmul_nbits_dp4a_f16zp for M=1 and M=4.
      for (int M : {1, 4}) {
        const auto A = randHalf(static_cast<size_t>(M) * K, ++seed, -0.5f, 0.5f);
        const F16Seg seg = makeF16Seg(256, K, gs, ++seed);
        void *dA = upload(A), *dB = upload(seg.B), *dS = upload(seg.scales), *dZ = upload(seg.zp);
        void *dO = alloc(static_cast<size_t>(M) * seg.N * sizeof(__half));
        void *dQ = alloc(static_cast<size_t>(M) * K);
        void *dQs = alloc(static_cast<size_t>(M) * (K / gs) * sizeof(float));
        HIP_CHECK(hipMemset(dO, 0xFF, static_cast<size_t>(M) * seg.N * sizeof(__half)));
        const int rc = hip_matmul_nbits_dp4a_f16zp(nullptr, dA, dB, dS, dZ, nullptr, dO,
                                                   M, seg.N, K, gs, dQ, dQs);
        const Bytes got = download(dO, static_cast<size_t>(M) * seg.N * sizeof(__half));
        std::vector<float> ref;
        for (int m = 0; m < M; ++m) {
          const auto r = f16SegRef(seg, K, gs, A.data() + static_cast<size_t>(m) * K);
          ref.insert(ref.end(), r.begin(), r.end());
        }
        const double l2 = rc == 0 ? relL2(got, ref) : 1.0;
        char what[128];
        std::snprintf(what, sizeof(what), "dp4a_f16zp M=%d N=%d K=%d gs=%d rc=%d relL2=%.3e",
                      M, seg.N, K, gs, rc, l2);
        verdict(rc == 0 && l2 < 2e-2, what);
        for (void* p : {dA, dB, dS, dZ, dO, dQ, dQs}) HIP_CHECK(hipFree(p));
      }

      // Grouped hip_matmul_nbits_dp4a_group_f16zp (M=1) and group_rows_f16zp (M=3).
      for (int epi : {HIP_MATMUL_GROUP_EPI_CONCAT, HIP_MATMUL_GROUP_EPI_SILU_MUL}) {
        const std::vector<int> widths =
            epi == HIP_MATMUL_GROUP_EPI_SILU_MUL ? std::vector<int>{256, 256}
                                                 : std::vector<int>{256, 136, 128};
        const int nseg = static_cast<int>(widths.size());
        const int outs = epi == HIP_MATMUL_GROUP_EPI_SILU_MUL ? 1 : nseg;
        for (int M : {1, 3}) {
          const auto A = randHalf(static_cast<size_t>(M) * K, ++seed, -0.5f, 0.5f);
          std::vector<F16Seg> segs;
          for (int n : widths) segs.push_back(makeF16Seg(n, K, gs, ++seed));
          void* dA = upload(A);
          const void* B[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
          const void* S[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
          const void* Z[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
          void* O[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
          int64_t N[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
          for (int i = 0; i < nseg; ++i) {
            B[i] = upload(segs[i].B);
            S[i] = upload(segs[i].scales);
            Z[i] = upload(segs[i].zp);
            O[i] = i < outs ? alloc(static_cast<size_t>(M) * segs[i].N * sizeof(__half)) : nullptr;
            N[i] = segs[i].N;
          }
          void* dQ = alloc(static_cast<size_t>(M) * K);
          void* dQs = alloc(static_cast<size_t>(M) * (K / gs) * sizeof(float));
          for (int i = 0; i < outs; ++i)
            HIP_CHECK(hipMemset(O[i], 0xFF, static_cast<size_t>(M) * segs[i].N * sizeof(__half)));
          const int rc =
              M == 1 ? hip_matmul_nbits_dp4a_group_f16zp(nullptr, dA, nseg, B, S, Z, O, N, K, gs,
                                                         epi, /*quantize_a=*/1, dQ, dQs)
                     : hip_matmul_nbits_dp4a_group_rows_f16zp(nullptr, dA, M, nseg, B, S, Z, O, N,
                                                              K, gs, epi, /*quantize_a=*/1, dQ, dQs);
          double worst_l2 = 0.0;
          if (rc == 0) {
            if (epi == HIP_MATMUL_GROUP_EPI_SILU_MUL) {
              const Bytes got = download(O[0], static_cast<size_t>(M) * segs[0].N * sizeof(__half));
              std::vector<float> ref;
              for (int m = 0; m < M; ++m) {
                const auto g = f16SegRef(segs[0], K, gs, A.data() + static_cast<size_t>(m) * K);
                const auto u = f16SegRef(segs[1], K, gs, A.data() + static_cast<size_t>(m) * K);
                for (int n = 0; n < segs[0].N; ++n)
                  ref.push_back(siluMulRef(__half2float(__float2half(g[n])),
                                           __half2float(__float2half(u[n]))));
              }
              worst_l2 = relL2(got, ref);
            } else {
              for (int i = 0; i < nseg; ++i) {
                const Bytes got = download(O[i], static_cast<size_t>(M) * segs[i].N * sizeof(__half));
                std::vector<float> ref;
                for (int m = 0; m < M; ++m) {
                  const auto r = f16SegRef(segs[i], K, gs, A.data() + static_cast<size_t>(m) * K);
                  ref.insert(ref.end(), r.begin(), r.end());
                }
                worst_l2 = std::max(worst_l2, relL2(got, ref));
              }
            }
          }
          char what[160];
          std::snprintf(what, sizeof(what),
                        "dp4a_group_f16zp %s M=%d K=%d gs=%d rc=%d relL2=%.3e",
                        epi == HIP_MATMUL_GROUP_EPI_SILU_MUL ? "silu_mul" : "concat",
                        M, K, gs, rc, worst_l2);
          verdict(rc == 0 && worst_l2 < 3e-2, what);
          for (int i = 0; i < nseg; ++i) {
            HIP_CHECK(hipFree(const_cast<void*>(B[i])));
            HIP_CHECK(hipFree(const_cast<void*>(S[i])));
            HIP_CHECK(hipFree(const_cast<void*>(Z[i])));
            if (O[i]) HIP_CHECK(hipFree(O[i]));
          }
          for (void* p : {dA, dQ, dQs}) HIP_CHECK(hipFree(p));
        }
      }
    }
  }
}

// A @ W^T in fp32 for one activation row `a` against a segment's weights.
static std::vector<float> segmentRef(const Segment& s, int K, int gs, const __half* a) {
  const int groups = K / gs;
  std::vector<float> af(K);
  for (int k = 0; k < K; ++k) af[k] = __half2float(a[k]);
  std::vector<float> ref(s.N);
  for (int n = 0; n < s.N; ++n) {
    float acc = 0.f;
    for (int g = 0; g < groups; ++g) {
      const size_t gi = static_cast<size_t>(n) * groups + g;
      const float scale = __half2float(s.scales[gi]);
      const float zp = s.zp.empty() ? 8.f : static_cast<float>(s.zp[gi]);
      for (int k = g * gs; k < (g + 1) * gs; ++k) {
        const uint8_t byte = s.B[static_cast<size_t>(n) * (K / 2) + k / 2];
        const int w = (k & 1) ? (byte >> 4) : (byte & 15);
        acc += af[k] * (w - zp) * scale;
      }
    }
    ref[n] = acc;
  }
  return ref;
}

// hip_matmul_nbits_dp4a_group_rows at 2..8 rows: every tile_m (2, 4, 8) with
// rows that fill it and rows that do not, segments that end mid-tile, one of a
// single column, every block size (at 2..4 rows 128 threads from K = 4096 and
// 256 from 8192, else 64), group sizes 32 and 128, with and without zero
// points. Each output is checked against the CPU reference. In lookup mode it
// must also equal, byte for byte, hip_matmul_nbits_dp4a run on that segment
// alone, which is what the group ran before and launches the same block size;
// a tuned config (MODE=autotune) may sum a column's chunks in another order.
static void dp4aGroupRows() {
  struct Shape { int K; std::vector<int> N; std::vector<int> M; };
  const Shape shapes[] = {
      {2048, {256, 512, 512, 1}, {2, 3, 4, 5, 7, 8}},
      {8192, {256, 4}, {2, 3, 5, 8}},
      {4096, {300, 5}, {2, 4, 7}},
      {1024, {512, 136, 136, 264}, {2, 4, 6}},
      {1024, {2050, 1100}, {2, 3, 4, 8}},
  };
  // kernel_ut_main.cpp passes the mode in this variable; unset means lookup.
  const char* mode_env = std::getenv("HIPDNN_MATMUL_AUTOTUNE_MODE");
  const bool lookup = !mode_env || std::strcmp(mode_env, "lookup") == 0;
  unsigned seed = 12000;
  for (const auto& sh : shapes)
    for (int gs : {32, 128})
      for (bool zero : {false, true}) {
        const int max_m = *std::max_element(sh.M.begin(), sh.M.end());
        const auto A = randHalf(static_cast<size_t>(max_m) * sh.K, ++seed, -0.5f, 0.5f);
        std::vector<Segment> segs;
        for (int n : sh.N) segs.push_back(makeSegment(n, sh.K, gs, zero, ++seed, A));
        const int nseg = static_cast<int>(segs.size());
        // refs[s][m]: segment s, row m.
        std::vector<std::vector<std::vector<float>>> refs(nseg);
        for (int s = 0; s < nseg; ++s)
          for (int m = 0; m < max_m; ++m)
            refs[s].push_back(segmentRef(segs[s], sh.K, gs, A.data() + static_cast<size_t>(m) * sh.K));
        void* dA = upload(A);
        const void* B[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
        const void* S[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
        const void* Z[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
        void* O[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
        int64_t N[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {};
        for (int s = 0; s < nseg; ++s) {
          B[s] = upload(segs[s].B);
          S[s] = upload(segs[s].scales);
          Z[s] = zero ? upload(segs[s].zp) : nullptr;
          O[s] = alloc(static_cast<size_t>(max_m) * segs[s].N * sizeof(__half));
          N[s] = segs[s].N;
        }
        void* q = alloc(static_cast<size_t>(max_m) * sh.K);
        void* sc = alloc(static_cast<size_t>(max_m) * sh.K / gs * sizeof(float));
        std::string widths;
        for (int n : sh.N) widths += (widths.empty() ? "" : "+") + std::to_string(n);
        for (int M : sh.M) {
          // 0xFFFF is an fp16 NaN: an output the kernel never writes fails.
          for (int s = 0; s < nseg; ++s)
            HIP_CHECK(hipMemset(O[s], 0xFF, static_cast<size_t>(max_m) * segs[s].N * sizeof(__half)));
          const int rc = hip_matmul_nbits_dp4a_group_rows(nullptr, dA, M, nseg, B, S,
                                                          zero ? Z : nullptr, O, N, sh.K, gs,
                                                          HIP_MATMUL_GROUP_EPI_CONCAT,
                                                          /*quantize_a=*/1, q, sc);
          std::vector<Bytes> got(nseg);
          for (int s = 0; s < nseg; ++s)
            got[s] = download(O[s], static_cast<size_t>(M) * segs[s].N * sizeof(__half));
          // A producer's copy (32-element groups): the rows quantized on their
          // own, then read without quantizing again.
          int rc_copy = 0;
          bool copy_same = true;
          if (gs == 32) {
            void* q2 = alloc(static_cast<size_t>(M) * sh.K);
            void* s2 = alloc(static_cast<size_t>(M) * sh.K / 32 * sizeof(float));
            rc_copy = hip_matmul_nbits_quant_act_i8(nullptr, dA, M, sh.K, 32, q2, s2);
            for (int s = 0; s < nseg; ++s)
              HIP_CHECK(hipMemset(O[s], 0xFF, static_cast<size_t>(max_m) * segs[s].N * sizeof(__half)));
            if (rc_copy == 0)
              rc_copy = hip_matmul_nbits_dp4a_group_rows(nullptr, nullptr, M, nseg, B, S,
                                                         zero ? Z : nullptr, O, N, sh.K, gs,
                                                         HIP_MATMUL_GROUP_EPI_CONCAT, /*quantize_a=*/0, q2, s2);
            for (int s = 0; s < nseg; ++s)
              copy_same = copy_same &&
                          got[s] == download(O[s], static_cast<size_t>(M) * segs[s].N * sizeof(__half));
            HIP_CHECK(hipFree(q2));
            HIP_CHECK(hipFree(s2));
          }
          int errors = 0, rc_single = 0;
          bool same = true;
          double ssd = 0.0, ssr = 0.0;
          for (int s = 0; s < nseg; ++s) {
            for (int m = 0; m < M; ++m)
              for (int n = 0; n < segs[s].N; ++n) {
                __half h;
                std::memcpy(&h, &got[s][2 * (static_cast<size_t>(m) * segs[s].N + n)], 2);
                const float g = __half2float(h), r = refs[s][m][n], d = std::fabs(g - r);
                if (!(d <= std::fabs(r) * 0.05f + 0.1f) && errors++ == 0)
                  std::printf("    first mismatch seg %d row %d [%d]: got %g ref %g\n", s, m, n, g, r);
                ssd += double(d) * d;
                ssr += double(r) * r;
              }
            HIP_CHECK(hipMemset(O[s], 0xFF, static_cast<size_t>(max_m) * segs[s].N * sizeof(__half)));
            rc_single |= hip_matmul_nbits_dp4a(nullptr, dA, B[s], S[s], Z[s], nullptr, O[s], M,
                                               segs[s].N, sh.K, gs, q, sc);
            same = same &&
                   got[s] == download(O[s], static_cast<size_t>(M) * segs[s].N * sizeof(__half));
          }
          const double rel_l2 = ssr > 0.0 ? std::sqrt(ssd / ssr) : std::sqrt(ssd);
          char what[192];
          std::snprintf(what, sizeof(what),
                        "dp4a_group_rows M=%d N=%s K=%d gs=%d zp=%d rc=%d/%d/%d relL2=%.3e "
                        "per-segment %s copy %s",
                        M, widths.c_str(), sh.K, gs, zero, rc, rc_single, rc_copy, rel_l2,
                        same ? "equal" : lookup ? "DIFFERS" : "differs (tuned config)",
                        gs != 32 ? "n/a" : copy_same ? "equal" : "DIFFERS");
          verdict(rc == 0 && rc_single == 0 && rc_copy == 0 && copy_same && errors == 0 &&
                      rel_l2 < 2e-2 && (same || !lookup),
                  what);
        }
        for (int s = 0; s < nseg; ++s) {
          HIP_CHECK(hipFree(const_cast<void*>(B[s])));
          HIP_CHECK(hipFree(const_cast<void*>(S[s])));
          if (Z[s]) HIP_CHECK(hipFree(const_cast<void*>(Z[s])));
          HIP_CHECK(hipFree(O[s]));
        }
        for (void* p : {dA, q, sc}) HIP_CHECK(hipFree(p));
      }

  // Row counts and shapes it leaves to the other paths are refused, not run.
  {
    const void* B[2] = {};
    void* O[2] = {};
    struct Bad { const char* why; int64_t M; int nseg; int64_t K, gs; };
    const Bad bad[] = {
        {"1 row", 1, 2, 1024, 32},
        {"9 rows", 9, 2, 1024, 32},
        {"K 512 at 2 rows (column-per-thread range)", 2, 2, 512, 32},
        {"K 640 at 5 rows (column-per-thread range)", 5, 2, 640, 32},
        {"block_size 48", 2, 1, 960, 48},
        {"K not a multiple of block_size", 2, 1, 1056, 64},
        {"5 segments", 2, 5, 1024, 32},
    };
    for (const auto& c : bad) {
      const int64_t N[2] = {640, 640};
      const int rc = hip_matmul_nbits_dp4a_group_rows(nullptr, nullptr, c.M, c.nseg, B, B,
                                                      nullptr, O, N, c.K, c.gs,
                                                      HIP_MATMUL_GROUP_EPI_CONCAT,
                                                      /*quantize_a=*/1, nullptr, nullptr);
      const bool takes = hip_matmul_nbits_dp4a_group_rows_supported(c.M, c.K, c.gs) != 0;
      char what[160];
      std::snprintf(what, sizeof(what), "dp4a_group_rows refuses %s rc=%d supported=%d", c.why,
                    rc, takes);
      verdict(rc == hipErrorInvalidValue && (c.nseg > 4 || !takes), what);
    }
    const bool k640 = hip_matmul_nbits_dp4a_group_rows_supported(4, 640, 32) != 0;
    verdict(k640, "dp4a_group_rows takes K 640 at 4 rows (K-parallel range)");
  }
}

// hip_matmul_nbits_dp4a_group_rows with the SiLU epilogue (gate, up) at 2..8
// rows: every tile_m with rows that fill it and rows that do not, every block
// size (128 threads at 2..4 rows from K = 4096), group sizes 32 and 128, with
// and without zero points. Checked against silu(gate) * up of the CPU
// reference, and in lookup mode against the per-segment path it replaces
// (hip_matmul_nbits_dp4a on each weight, then hip_matmul_nbits_silu_mul) byte
// for byte, also when it reads a producer's int8 copy instead of quantizing.
static void dp4aGroupRowsSilu() {
  struct Shape { int K, N; std::vector<int> M; };
  const Shape shapes[] = {{2560, 7680, {2, 3, 4}}, {2048, 512, {2, 5, 8}}, {4096, 136, {3, 4, 7}}};
  const char* mode_env = std::getenv("HIPDNN_MATMUL_AUTOTUNE_MODE");
  const bool lookup = !mode_env || std::strcmp(mode_env, "lookup") == 0;
  auto silu = [](float g, float u) {
    const float s = __half2float(__float2half(1.0f / (1.0f + std::exp(-g))));
    return __half2float(__float2half(__half2float(__float2half(g * s)) * u));
  };
  unsigned seed = 13000;
  for (const auto& sh : shapes)
    for (int gs : {32, 128})
      for (bool zero : {false, true}) {
        const int max_m = *std::max_element(sh.M.begin(), sh.M.end());
        const size_t on = static_cast<size_t>(max_m) * sh.N;
        const auto A = randHalf(static_cast<size_t>(max_m) * sh.K, ++seed, -0.5f, 0.5f);
        Segment segs[2] = {makeSegment(sh.N, sh.K, gs, zero, ++seed, A),
                           makeSegment(sh.N, sh.K, gs, zero, ++seed, A)};
        // ref and its tolerance: the GEMV tolerance of the concat test on each
        // projection, carried through silu(g) * u to first order.
        std::vector<std::vector<float>> ref(max_m), tol(max_m);
        for (int m = 0; m < max_m; ++m) {
          const __half* a = A.data() + static_cast<size_t>(m) * sh.K;
          const auto g = segmentRef(segs[0], sh.K, gs, a), u = segmentRef(segs[1], sh.K, gs, a);
          for (int n = 0; n < sh.N; ++n) {
            const float gv = __half2float(__float2half(g[n])), uv = __half2float(__float2half(u[n]));
            const float sig = 1.0f / (1.0f + std::exp(-gv));
            const float dsilu = std::fabs(sig * (1.0f + gv * (1.0f - sig)));
            const float dg = std::fabs(gv) * 0.05f + 0.1f, du = std::fabs(uv) * 0.05f + 0.1f;
            ref[m].push_back(silu(gv, uv));
            tol[m].push_back(dsilu * std::fabs(uv) * dg + std::fabs(gv * sig) * du + dg * du +
                             std::fabs(ref[m].back()) * 0.01f + 1e-3f);
          }
        }
        void* dA = upload(A);
        const void* B[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {upload(segs[0].B), upload(segs[1].B)};
        const void* S[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {upload(segs[0].scales), upload(segs[1].scales)};
        const void* Z[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {zero ? upload(segs[0].zp) : nullptr,
                                                        zero ? upload(segs[1].zp) : nullptr};
        const int64_t N[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {sh.N, sh.N};
        void* out = alloc(on * sizeof(__half));
        void* gate = alloc(on * sizeof(__half));
        void* up = alloc(on * sizeof(__half));
        void* q = alloc(static_cast<size_t>(max_m) * sh.K);
        void* sc = alloc(static_cast<size_t>(max_m) * sh.K / gs * sizeof(float));
        for (int M : sh.M) {
          const size_t bytes = static_cast<size_t>(M) * sh.N * sizeof(__half);
          void* O[HIP_MATMUL_GROUP_MAX_SEGMENTS] = {out, nullptr};
          HIP_CHECK(hipMemset(out, 0xFF, on * sizeof(__half)));
          const int rc = hip_matmul_nbits_dp4a_group_rows(nullptr, dA, M, 2, B, S, zero ? Z : nullptr, O,
                                                          N, sh.K, gs, HIP_MATMUL_GROUP_EPI_SILU_MUL,
                                                          /*quantize_a=*/1, q, sc);
          const Bytes got = download(out, bytes);
          // The path it replaces.
          int rc_split = hip_matmul_nbits_dp4a(nullptr, dA, B[0], S[0], Z[0], nullptr, gate, M, sh.N,
                                               sh.K, gs, q, sc);
          rc_split |= hip_matmul_nbits_dp4a(nullptr, dA, B[1], S[1], Z[1], nullptr, up, M, sh.N, sh.K,
                                            gs, q, sc);
          rc_split |= hip_matmul_nbits_silu_mul(nullptr, gate, up, gate, static_cast<int64_t>(M) * sh.N);
          const bool same = got == download(gate, bytes);
          // A producer's copy (32-element groups), read without quantizing again.
          int rc_copy = 0;
          bool copy_same = true;
          if (gs == 32) {
            rc_copy = hip_matmul_nbits_quant_act_i8(nullptr, dA, M, sh.K, 32, q, sc);
            HIP_CHECK(hipMemset(out, 0xFF, on * sizeof(__half)));
            if (rc_copy == 0)
              rc_copy = hip_matmul_nbits_dp4a_group_rows(nullptr, nullptr, M, 2, B, S, zero ? Z : nullptr,
                                                         O, N, sh.K, gs, HIP_MATMUL_GROUP_EPI_SILU_MUL,
                                                         /*quantize_a=*/0, q, sc);
            copy_same = got == download(out, bytes);
          }
          int errors = 0;
          double ssd = 0.0, ssr = 0.0;
          for (int m = 0; m < M; ++m)
            for (int n = 0; n < sh.N; ++n) {
              __half h;
              std::memcpy(&h, &got[2 * (static_cast<size_t>(m) * sh.N + n)], 2);
              const float g = __half2float(h), r = ref[m][n], d = std::fabs(g - r);
              if (!(d <= tol[m][n]) && errors++ == 0)
                std::printf("    first mismatch row %d [%d]: got %g ref %g tol %g\n", m, n, g, r,
                            tol[m][n]);
              ssd += double(d) * d;
              ssr += double(r) * r;
            }
          const double rel_l2 = ssr > 0.0 ? std::sqrt(ssd / ssr) : std::sqrt(ssd);
          char what[192];
          std::snprintf(what, sizeof(what),
                        "dp4a_group_rows silu M=%d N=%d K=%d gs=%d zp=%d rc=%d/%d/%d relL2=%.3e "
                        "split path %s copy %s",
                        M, sh.N, sh.K, gs, zero, rc, rc_split, rc_copy, rel_l2,
                        same ? "equal" : lookup ? "DIFFERS" : "differs (tuned config)",
                        gs != 32 ? "n/a" : copy_same ? "equal" : "DIFFERS");
          verdict(rc == 0 && rc_split == 0 && rc_copy == 0 && copy_same && errors == 0 &&
                      rel_l2 < 2e-2 && (same || !lookup),
                  what);
        }
        for (int s = 0; s < 2; ++s) {
          HIP_CHECK(hipFree(const_cast<void*>(B[s])));
          HIP_CHECK(hipFree(const_cast<void*>(S[s])));
          if (Z[s]) HIP_CHECK(hipFree(const_cast<void*>(Z[s])));
        }
        for (void* p : {dA, out, gate, up, q, sc}) HIP_CHECK(hipFree(p));
      }

  // Groups the SiLU epilogue does not take are refused.
  {
    const void* B[3] = {};
    void* O[3] = {};
    struct Bad { const char* why; int nseg; int64_t N0, N1; };
    const Bad bad[] = {{"unequal N", 2, 640, 512}, {"3 segments", 3, 640, 640}, {"1 segment", 1, 640, 640}};
    for (const auto& c : bad) {
      const int64_t N[3] = {c.N0, c.N1, c.N1};
      const int rc = hip_matmul_nbits_dp4a_group_rows(nullptr, nullptr, 3, c.nseg, B, B, nullptr, O, N, 1024,
                                                      32, HIP_MATMUL_GROUP_EPI_SILU_MUL,
                                                      /*quantize_a=*/1, nullptr, nullptr);
      char what[128];
      std::snprintf(what, sizeof(what), "dp4a_group_rows silu refuses %s rc=%d", c.why, rc);
      verdict(rc == hipErrorInvalidValue, what);
    }
  }
}

static int run() {
  cases_run = cases_failed = 0;
  skipRmsNorm();
  preMix();
  upPreMix();
  postMixNormQuant();
  postMixNormRowCounts();
  siluMul();
  dp4aGroup();
  dp4aGroupRows();
  dp4aGroupRowsSilu();
  std::printf("\nGrouped dp4a and activation copies: %d cases, %d failed\n", cases_run,
              cases_failed);
  return cases_failed == 0 ? 0 : 1;
}

}  // namespace group

// ============================================================
// MLA decode projections on int4 kv_b_proj rows. hip_mla_absorb_q_int4 is
// checked against a CPU reference (fp32 sum of the dequantized weights) and
// must copy the rotary tail bit for bit; hip_matmul_nbits_m1_smallk_heads
// must give, head by head, the bytes of hip_matmul_nbits_m1_smallk on that
// head's activation row and weight rows. Shapes: Mistral-Small-4 (32 heads,
// latent 256, block 128, no zero points), GLM-4.7-Flash (20 heads, latent
// 512, block 32, zero points), a partial 256-wide tile and the widest rows.
// ============================================================
namespace mla {

using group::Bytes;
using group::alloc;
using group::download;
using group::randHalf;
using group::upload;

static int cases_run = 0, cases_failed = 0;

static void verdict(bool pass, const char* what) {
  ++cases_run;
  if (!pass) ++cases_failed;
  std::printf("  %s  %s\n", what, pass ? "PASS" : "*** FAIL ***");
}

struct Weights {
  std::vector<uint8_t> packed, zp;  // zp empty: implied 8
  std::vector<__half> scales;
  std::vector<float> deq;           // [N, K]
};

// MatMulNBits layout: row-major [N, K/2], low nibble first, one fp16 scale
// and (optionally) one unpacked uint8 zero point per (row, block).
static Weights makeWeights(int64_t N, int64_t K, int64_t bs, bool zero, unsigned seed) {
  std::mt19937 rng(seed);
  std::uniform_int_distribution<int> q(0, 15), z(6, 10);
  std::uniform_real_distribution<float> sc(0.01f, 0.05f);
  const int64_t kb = K / bs;
  Weights w;
  w.packed.assign(static_cast<size_t>(N * K / 2), 0);
  w.scales.resize(static_cast<size_t>(N * kb));
  if (zero) w.zp.resize(static_cast<size_t>(N * kb));
  w.deq.resize(static_cast<size_t>(N * K));
  for (int64_t g = 0; g < N * kb; ++g) {
    w.scales[g] = __float2half(sc(rng));
    if (zero) w.zp[g] = static_cast<uint8_t>(z(rng));
  }
  for (int64_t n = 0; n < N; ++n)
    for (int64_t k = 0; k < K; ++k) {
      const int v = q(rng);
      w.packed[(n * K + k) / 2] |= static_cast<uint8_t>(k % 2 ? v << 4 : v);
      const int64_t g = n * kb + k / bs;
      const float zp = zero ? static_cast<float>(w.zp[g]) : 8.f;
      w.deq[n * K + k] = __half2float(w.scales[g]) * (static_cast<float>(v) - zp);
    }
  return w;
}

struct Dev {
  void *B = nullptr, *S = nullptr, *Z = nullptr;
  explicit Dev(const Weights& w)
      : B(upload(w.packed)), S(upload(w.scales)), Z(w.zp.empty() ? nullptr : upload(w.zp)) {}
  ~Dev() {
    for (void* p : {B, S, Z})
      if (p) HIP_CHECK(hipFree(p));
  }
};

// Worst |got - ref| over the bound 2^-10 |ref| + 2^-14 max|ref|: fp16
// rounding of the result plus fp32 reordering.
static double worstRatio(const std::vector<__half>& got, const std::vector<double>& ref) {
  double peak = 0, worst = 0;
  for (double r : ref) peak = std::max(peak, std::fabs(r));
  for (size_t i = 0; i < ref.size(); ++i) {
    const double g = __half2float(got[i]);
    if (!std::isfinite(g)) return std::numeric_limits<double>::infinity();
    const double bound = std::ldexp(std::fabs(ref[i]), -10) + std::ldexp(peak, -14);
    worst = std::max(worst, std::fabs(g - ref[i]) / bound);
  }
  return worst;
}

static std::vector<__half> toHost(const Bytes& b) {
  std::vector<__half> h(b.size() / sizeof(__half));
  std::memcpy(h.data(), b.data(), b.size());
  return h;
}

static void absorb() {
  struct Shape { int64_t H, rows, K, R, bs; bool zero; const char* name; };
  const Shape shapes[] = {
      {32, 64, 256, 64, 128, false, "mistral-small-4"},
      {32, 64, 256, 64, 128, true, "mistral-small-4 zp"},
      {20, 192, 512, 64, 32, true, "glm-4.7-flash"},
      {20, 192, 512, 64, 32, false, "glm-4.7-flash no zp"},
      {3, 40, 96, 0, 32, true, "partial tile, no rope"},
      {2, 512, 384, 16, 64, false, "512 rows"},
  };
  for (const Shape& s : shapes) {
    const int64_t ldx = s.rows + s.R + 8, ldo = s.K + s.R + 16;
    const Weights w = makeWeights(s.H * s.rows, s.K, s.bs, s.zero, 7100 + s.rows);
    const auto x = randHalf(static_cast<size_t>(s.H * ldx), 7200 + s.K, -1.f, 1.f);
    Dev d(w);
    void* dx = upload(x);
    void* dout = alloc(s.H * ldo * sizeof(__half));
    const int rc = hip_mla_absorb_q_int4(nullptr, dx, ldx, d.B, d.S, d.Z, dout, ldo, s.H, s.rows,
                                         s.K, s.R, s.bs);
    const auto out = toHost(download(dout, s.H * ldo * sizeof(__half)));
    std::vector<__half> lat;
    std::vector<double> ref;
    bool rope_ok = true, pad_ok = true;
    for (int64_t h = 0; h < s.H; ++h) {
      for (int64_t k = 0; k < s.K; ++k) {
        double acc = 0;
        for (int64_t j = 0; j < s.rows; ++j)
          acc += static_cast<double>(__half2float(x[h * ldx + j])) *
                 w.deq[(h * s.rows + j) * s.K + k];
        ref.push_back(acc);
        lat.push_back(out[h * ldo + k]);
      }
      for (int64_t i = 0; i < s.R; ++i)
        rope_ok = rope_ok && std::memcmp(&out[h * ldo + s.K + i], &x[h * ldx + s.rows + i], 2) == 0;
      for (int64_t i = s.K + s.R; i < ldo; ++i) {
        uint16_t v;
        std::memcpy(&v, &out[h * ldo + i], 2);
        pad_ok = pad_ok && v == 0xA5A5;
      }
    }
    const double worst = worstRatio(lat, ref);
    char what[200];
    std::snprintf(what, sizeof(what),
                  "mla absorb %s H=%lld rows=%lld K=%lld R=%lld bs=%lld: error %.2f of bound, "
                  "rope %s, padding %s rc=%d",
                  s.name, (long long)s.H, (long long)s.rows, (long long)s.K, (long long)s.R,
                  (long long)s.bs, worst, rope_ok ? "equal" : "DIFFERS",
                  pad_ok ? "untouched" : "WRITTEN", rc);
    verdict(rc == 0 && worst <= 1.0 && rope_ok && pad_ok, what);
    for (void* p : {dx, dout}) HIP_CHECK(hipFree(p));
  }

  struct Bad { int64_t ldx, rows, K, R, ldo, bs; const char* why; };
  const Bad bad[] = {
      {600, 513, 256, 0, 256, 32, "rows 513"},
      {64, 64, 48, 0, 48, 16, "K 48"},
      {64, 64, 256, 0, 256, 16, "block 16"},
      {64, 64, 96, 0, 96, 64, "block 64 not dividing K 96"},
      {64, 64, 256, 64, 320, 32, "ldx below rows + R"},
      {128, 64, 256, 64, 300, 32, "ldo below K + R"},
  };
  for (const Bad& b : bad) {
    void* dummy = alloc(64);
    const int rc = hip_mla_absorb_q_int4(nullptr, dummy, b.ldx, dummy, dummy, nullptr, dummy, b.ldo,
                                         1, b.rows, b.K, b.R, b.bs);
    char what[128];
    std::snprintf(what, sizeof(what), "mla absorb refuses %s rc=%d", b.why, rc);
    verdict(rc == hipErrorInvalidValue, what);
    HIP_CHECK(hipFree(dummy));
  }
}

static void smallkHeads() {
  struct Shape { int64_t H, n, K, bs; bool zero; const char* name; };
  const Shape shapes[] = {
      {32, 128, 256, 128, false, "mistral-small-4"},
      {20, 256, 512, 32, true, "glm-4.7-flash"},
      {3, 16, 32, 32, true, "16 columns per head"},
  };
  for (const Shape& s : shapes) {
    const int64_t lda = s.K + 64, kb = s.K / s.bs;
    const Weights w = makeWeights(s.H * s.n, s.K, s.bs, s.zero, 7300 + s.n);
    const auto a = randHalf(static_cast<size_t>(s.H * lda), 7400 + s.K, -1.f, 1.f);
    Dev d(w);
    void* da = upload(a);
    const size_t out_bytes = s.H * s.n * sizeof(__half);
    void* dout = alloc(out_bytes);
    void* dref = alloc(out_bytes);
    const int rc = hip_matmul_nbits_m1_smallk_heads(nullptr, da, lda, d.B, d.S, d.Z, dout, s.H,
                                                    s.n, s.K, s.bs);
    int rc_ref = 0;
    for (int64_t h = 0; h < s.H; ++h)
      rc_ref |= hip_matmul_nbits_m1_smallk(
          nullptr, static_cast<const __half*>(da) + h * lda,
          static_cast<const uint8_t*>(d.B) + h * s.n * s.K / 2,
          static_cast<const __half*>(d.S) + h * s.n * kb,
          d.Z ? static_cast<const uint8_t*>(d.Z) + h * s.n * kb : nullptr, nullptr,
          static_cast<__half*>(dref) + h * s.n, s.n, s.K, s.bs);
    const Bytes got = download(dout, out_bytes), per_head = download(dref, out_bytes);
    std::vector<double> ref;
    for (int64_t h = 0; h < s.H; ++h)
      for (int64_t i = 0; i < s.n; ++i) {
        double acc = 0;
        for (int64_t k = 0; k < s.K; ++k)
          acc += static_cast<double>(__half2float(a[h * lda + k])) *
                 w.deq[(h * s.n + i) * s.K + k];
        ref.push_back(acc);
      }
    const double worst = worstRatio(toHost(got), ref);
    char what[200];
    std::snprintf(what, sizeof(what),
                  "m1_smallk_heads %s H=%lld n=%lld K=%lld bs=%lld: per-head calls %s, error "
                  "%.2f of bound rc=%d/%d",
                  s.name, (long long)s.H, (long long)s.n, (long long)s.K, (long long)s.bs,
                  got == per_head ? "equal" : "DIFFER", worst, rc, rc_ref);
    verdict(rc == 0 && rc_ref == 0 && got == per_head && worst <= 1.0, what);
    for (void* p : {da, dout, dref}) HIP_CHECK(hipFree(p));
  }

  struct Bad { int64_t lda, n, K, bs; const char* why; };
  const Bad bad[] = {
      {256, 8, 256, 32, "n 8"},
      {544, 16, 544, 32, "K 544"},
      {200, 16, 256, 32, "lda below K"},
      {256, 16, 256, 16, "block 16"},
  };
  for (const Bad& b : bad) {
    void* dummy = alloc(64);
    const int rc = hip_matmul_nbits_m1_smallk_heads(nullptr, dummy, b.lda, dummy, dummy, nullptr,
                                                    dummy, 2, b.n, b.K, b.bs);
    char what[128];
    std::snprintf(what, sizeof(what), "m1_smallk_heads refuses %s rc=%d", b.why, rc);
    verdict(rc == hipErrorInvalidValue, what);
    HIP_CHECK(hipFree(dummy));
  }
}

static int run() {
  absorb();
  smallkHeads();
  std::printf("\nMLA int4 decode projections: %d cases, %d failed\n", cases_run,
              cases_failed);
  return cases_failed == 0 ? 0 : 1;
}

}  // namespace mla

// ============================================================
// Scratch that does not fit. A K % 32 != 0 call copies A into a zero-padded
// scratch buffer that grows with M, whichever WMMA config serves it. With the
// device full, a call that has to grow the buffer returns hipErrorOutOfMemory
// without launching and leaves no pending error; once memory is back the same
// call succeeds and matches the reference. It runs only with
// HIPDNN_UT_SCRATCH_OOM=1: filling the device takes system memory on an APU.
// ============================================================
namespace scratch_oom {

constexpr int kK = 4304, kN = 256, kGs = 32;

struct Call {
  int M;
  CaseData d;
  void *A = nullptr, *B = nullptr, *S = nullptr, *C = nullptr;
};

static void upload(Call& c) {
  HIP_CHECK(hipMalloc(&c.A, c.d.A16.size() * sizeof(__half)));
  HIP_CHECK(hipMalloc(&c.B, c.d.Bpacked.size()));
  HIP_CHECK(hipMalloc(&c.S, c.d.scales.size() * sizeof(__half)));
  HIP_CHECK(hipMalloc(&c.C, c.d.Cref16.size() * sizeof(__half)));
  HIP_CHECK(hipMemcpy(c.A, c.d.A16.data(), c.d.A16.size() * sizeof(__half),
                      hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(c.B, c.d.Bpacked.data(), c.d.Bpacked.size(), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(c.S, c.d.scales.data(), c.d.scales.size() * sizeof(__half),
                      hipMemcpyHostToDevice));
}

static void release(Call& c) {
  hipFree(c.A);
  hipFree(c.B);
  hipFree(c.S);
  hipFree(c.C);
}

static int invoke(hipStream_t stream, const Call& c) {
  // 0xFFFF is an fp16 NaN: an output the kernel never writes fails.
  HIP_CHECK(hipMemset(c.C, 0xFF, c.d.Cref16.size() * sizeof(__half)));
  const int rc = hip_matmul_nbits(stream, c.A, c.B, c.S, nullptr, nullptr, c.C,
                                  c.M, kN, kK, 1, 4, kGs, 2, 2, nullptr, nullptr);
  HIP_CHECK(hipStreamSynchronize(stream));
  return rc;
}

static bool matches(const Call& c) {
  std::vector<__half> out(c.d.Cref16.size());
  HIP_CHECK(hipMemcpy(out.data(), c.C, out.size() * sizeof(__half), hipMemcpyDeviceToHost));
  for (size_t i = 0; i < out.size(); ++i) {
    const float g = half_to_float(out[i]);
    const float r = half_to_float(c.d.Cref16[i]);
    if (!(std::fabs(g - r) <= std::fabs(r) * 0.05f + 0.1f) || !std::isfinite(g)) return false;
  }
  return true;
}

// Takes device memory until none is left, largest pieces first.
static std::vector<void*> fillDevice() {
  std::vector<void*> taken;
  for (size_t piece = size_t(256) << 20; piece >= (size_t(1) << 20); piece /= 4) {
    void* p = nullptr;
    while (hipMalloc(&p, piece) == hipSuccess) taken.push_back(p);
  }
  (void)hipGetLastError();
  return taken;
}

static int run() {
  // The M=32 call sizes the buffer and loads the kernels; the M=512 one needs
  // 16x the buffer (4.4 MB). (Not "small": windows.h defines it as a macro.)
  Call m32{32}, m512{512};
  genCase(m32.M, kK, kN, kGs, /*zero=*/false, /*fp32=*/false, 9500u, m32.d);
  genCase(m512.M, kK, kN, kGs, /*zero=*/false, /*fp32=*/false, 9501u, m512.d);
  // Held until the memory taken below is freed.
  hipdnn_ep_test::GpuExecutionScope gpu_execution([] { HIP_CHECK(hipDeviceSynchronize()); });
  hipStream_t stream;
  HIP_CHECK(hipStreamCreate(&stream));
  upload(m32);
  upload(m512);
  int fail = 0;
  auto expect = [&](bool ok, const char* what) {
    std::printf("  scratch OOM: %-58s %s\n", what, ok ? "PASS" : "*** FAIL ***");
    if (!ok) ++fail;
  };

  expect(invoke(stream, m32) == 0 && matches(m32), "M=32 before the device is full");

  std::vector<void*> taken = fillDevice();
  size_t free_bytes = 0, total_bytes = 0;
  HIP_CHECK(hipMemGetInfo(&free_bytes, &total_bytes));
  std::printf("  scratch OOM: device full, %zu KiB free\n", free_bytes >> 10);
  const int rc = invoke(stream, m512);
  const hipError_t pending = hipGetLastError();
  for (void* p : taken) HIP_CHECK(hipFree(p));
  expect(rc == static_cast<int>(hipErrorOutOfMemory),
         "M=512 on a full device returns hipErrorOutOfMemory");
  expect(pending == hipSuccess, "no pending error after it");

  expect(invoke(stream, m512) == 0 && matches(m512), "M=512 once memory is back");
  expect(invoke(stream, m32) == 0 && matches(m32), "M=32 on the grown buffer");

  release(m32);
  release(m512);
  HIP_CHECK(hipStreamDestroy(stream));
  std::printf("\nscratch OOM: %d failed\n", fail);
  return fail == 0 ? 0 : 1;
}

}  // namespace scratch_oom

// ============================================================
// Single-shape convenience path (make test_custom): in-process rng, no data
// files. SIZE=MxKxN GS=<group_size> [NO_ZEROS=1].
// ============================================================
static int runCustom(const sweep::Case& c) {
  return sweep::runOne(c, /*idx=*/0) ? 0 : 1;
}

static int runMain(int argc, char* argv[]) {
  if (argc == 2 && std::strcmp(argv[1], "--list-configs") == 0) {
    for (int cfg = 0; cfg < hip_matmul_nbits_u4_wmma_config_count(); ++cfg) {
      HipMatmulNBitsWmmaConfigDesc d{};
      if (hip_matmul_nbits_u4_wmma_config_desc(cfg, &d) != 0) return 2;
      std::printf("WMMA_CONFIG {\"config\":%d,\"bm\":%d,\"bn\":%d,\"swizzle\":%d,\"wt_m\":%d,\"wt_n\":%d,\"bk\":%d,\"fused\":%d,\"ext\":%d,\"variant\":%d}\n",
                  cfg, d.bm, d.bn, d.swizzle_n, d.wt_m, d.wt_n, d.bk,
                  d.fused, d.ext, d.variant);
    }
    return 0;
  }
  if (hipdnn_ep_test::timing::rankRequested()) {
    try {
      const auto rows = hipdnn_ep_test::timing::readRankRows("matmul_nbits/Xfp16_Wu4_Yfp16");
      for (size_t i = 0; i < rows.size(); ++i) {
        int m = 0, n = 0, k = 0, gs = 0, end = 0;
        if (std::sscanf(rows[i].shape.c_str(), "M%d_N%d_K%d_gs%d%n", &m, &n, &k, &gs, &end) != 4 ||
            m <= 0 || n <= 0 || k <= 0 || gs <= 0)
          throw std::invalid_argument("UT rank: malformed MatMulNBits shape");
        std::string suffix = rows[i].shape.substr(end);
        const bool no_zeros = suffix.rfind("_noz", 0) == 0;
        if (no_zeros) suffix.erase(0, 4);
        sweep::Case c{m, k, n, gs, !no_zeros, sweep::kFp32};
        if (!suffix.empty()) {
          int pitch = 0, used = 0;
          if (std::sscanf(suffix.c_str(), "_padrow_p%d%n", &pitch, &used) != 1 ||
              used != static_cast<int>(suffix.size()) || m < 8 || k % gs ||
              pitch != k / 2 + 128)
            throw std::invalid_argument("UT rank: malformed padded MatMulNBits shape");
          c.route = 2;
          c.b_row_bytes = pitch;
        }
        if (!sweep::runOne(c, static_cast<int>(i), &rows[i])) return 1;
      }
      HIP_CHECK(hipDeviceSynchronize());
      return 0;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "UT rank: %s\n", error.what()); return 1;
    }
  }
  hipdnn_ep_test::timing::printTimingMode();
  std::printf("custom_kernels MatMulNBits bits=4 (nibble-packed) Verification\n");
  std::printf("===============================================================\n");

  using namespace hipdnn_ep_test::input;
  sweep::Case single{0, 0, 0, 128, true, sweep::kFp32};
  bool have_custom = false, semantic_option = false, route_selected = false;
  auto choose_route = [&](int route) {
    if (route_selected && single.route != route)
      throw std::invalid_argument("conflicting --route/--dp4a/--b-row-bytes options");
    single.route = route;
    route_selected = true;
  };
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--help") {
      std::printf("usage: %s [MxKxN --group-size G --no-zeros --zp-type fp16|u8 --route nbits|dp4a|padrow] [--coverage 1|2|3]\n", argv[0]);
      return 0;
    }
    if (a == "--coverage") { (void)integer(value(argc, argv, i), "coverage", 1, 3); continue; }
    if (a == "--no-zeros") { single.zero = false; semantic_option = true; }
    else if (a == "--dp4a") { choose_route(1); semantic_option = true; }
    else if (a == "--b-row-bytes") { single.b_row_bytes = static_cast<int>(integer(value(argc, argv, i), "b-row-bytes")); choose_route(2); semantic_option = true; }
    else if (a == "--group-size") { single.gs = static_cast<int>(integer(value(argc, argv, i), "group-size")); semantic_option = true; }
    else if (a == "--zp-type") {
      const auto v = value(argc, argv, i);
      if (v != "fp16" && v != "u8") throw std::invalid_argument("--zp-type must be fp16 or u8");
      single.zp_u8 = v == "u8";
      semantic_option = true;
    } else if (a == "--route") {
      const auto v = value(argc, argv, i);
      if (v != "nbits" && v != "dp4a" && v != "padrow") throw std::invalid_argument("unknown --route");
      choose_route(v == "dp4a" ? 1 : v == "padrow" ? 2 : 0);
      semantic_option = true;
    } else if (!a.empty() && a[0] != '-') {
      if (have_custom) throw std::invalid_argument("only one MxKxN may be supplied");
      shape3(a, single.M, single.K, single.N);
      have_custom = true;
    } else throw std::invalid_argument("unknown argument: " + a);
  }
  if (semantic_option && !have_custom) throw std::invalid_argument("single-case options require MxKxN");
  if (have_custom) {
    const auto& c = single;
    if (c.K % 2 || c.gs % 2 || static_cast<int64_t>(c.K) + c.gs - 1 > std::numeric_limits<int>::max())
      throw std::invalid_argument("u4 requires even K/group-size and representable group geometry");
    (void)bytes({static_cast<uint64_t>(c.M), static_cast<uint64_t>(c.K)}, c.fp32 ? 4 : 2);
    (void)bytes({static_cast<uint64_t>(c.M), static_cast<uint64_t>(c.N)}, c.fp32 ? 4 : 2);
    (void)bytes({static_cast<uint64_t>(c.N), static_cast<uint64_t>(c.K)}, 1);
    if (c.route == 1 && (c.fp32 || c.M > 7 || c.K % 32 || c.K % c.gs || (c.zero && !c.zp_u8)))
      throw std::invalid_argument("dp4a requires fp16, M=1..7, 32-aligned K divisible by group-size and absent/u8 zero points");
    if (c.b_row_bytes && (c.route != 2 || c.b_row_bytes != c.K / 2 + 128))
      throw std::invalid_argument("--b-row-bytes must equal K/2+128 and select padrow");
    if (c.route == 2 && (c.fp32 || c.M < 2 || c.K % 32 || c.K % c.gs))
      throw std::invalid_argument("padrow requires fp16, M>=2 and 32-aligned K divisible by group-size");
  }
  hipDeviceProp_t prop;
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  std::printf("GPU: %s (arch: %s)\n", prop.name, prop.gcnArchName);
  if (have_custom) return runCustom(single);

  const int tier = hipdnn_ep_test::resolveCoverageTier(argc, argv);
  const int sweep_rc = sweep::run(tier);
  const int dp4a_rc = dp4a_rows::run();
  // The extended entries run on gfx1151 and gfx1201 only; elsewhere only the
  // sweep above applies.
  int forced_rc = 0;
  if (!hip_matmul_nbits_u4_wmma_ext_device())
    std::printf("SKIP: extended WMMA entries run on gfx1151 and gfx1201 only, "
                "not %s\n", prop.gcnArchName);
  else
    forced_rc = forced::run();
  const int frac_zp_rc = frac_zp::run();
  const int smallm_rc = smallm_dense::run();
  const int group_rc = group::run();
  const int mla_rc = mla::run();
  // Last: it fills the device for a moment.
  int oom_rc = 0;
  const char* oom = std::getenv("HIPDNN_UT_SCRATCH_OOM");
  if (!oom || std::strcmp(oom, "1") != 0)
    std::printf("SKIP: scratch OOM fills device memory; set HIPDNN_UT_SCRATCH_OOM=1 "
                "to run it\n");
  else if (hipdnn_device_is_wave64())
    std::printf("SKIP: scratch OOM needs the K-pad WMMA path, which wave64 %s does "
                "not take\n", prop.gcnArchName);
  else
    oom_rc = scratch_oom::run();
  return sweep_rc != 0 || dp4a_rc != 0 || forced_rc != 0 || frac_zp_rc != 0 ||
                 smallm_rc != 0 || group_rc != 0 || mla_rc != 0 || oom_rc != 0
             ? 1
             : 0;
}

int main(int argc, char* argv[]) {
  try { return runMain(argc, argv); }
  catch (const std::exception& error) {
    std::fprintf(stderr, "invalid UT input: %s\n", error.what());
    return 2;
  }
}
