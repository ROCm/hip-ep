/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 *
 * custom_kernels MatMulNBits bits=2 (uint2, 4-per-byte packed) Verification,
 * fp32 activations.
 *
 * Unit-test model: inputs and the CPU reference are generated in-process
 * (no python or on-disk data; timing uses unit_test/common/) -- inputs, the uint2 packing, and the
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
 * uint2 packing: value k occupies bits [2k, 2k+2) of row n's bitstream,
 * LSB-first (byte = v0 | v1<<2 | v2<<4 | v3<<6) -- a plain continuous 2-bit
 * stream, K/4 bytes/row, no group_size padding (2 divides 8 evenly and every
 * group_size here is a multiple of 4).
 *
 * A:      FP32 row-major [M, K]
 * B:      uint8 packed [N, K/4], 4 values/byte LSB-first
 * scales: FP16 [N, num_groups_k], per-column per-group
 * zeros:  per-group uint8 (default), packed 2-bit uint8 unpacked once through
 *         the production entry, or fractional fp16 (1.5), selected with
 *         --zp-format raw|packed|fp16; default zero point 2 when absent.
 * C:      FP32 row-major [M, N]
 */
#include "../../common/ut_gpu_execution_scope.h"
#include <hip/hip_runtime.h>
#include "../../common/hip_adaptive_timing.h"
#include "../../common/ut_matmul_nbits_rank_input.h"
#include <hip/hip_fp16.h>
#include "hip_custom_kernels.h"

#ifndef HIPDNN_KERNEL_UT_LINKS_SHARED_KERNELS
#include "matmul_nbits_autotune.h"

#ifndef HIPDNN_LUT_LINKED_EXTERNALLY
namespace hipdnn_ep {
namespace matmul_nbits_autotune {
Result resolve(const Request&, WmmaValidator, GemvValidator, void*) { return {}; }
Stats stats() { return {}; }
bool extendedConfigsMeasured() { return false; }
}  // namespace matmul_nbits_autotune
}  // namespace hipdnn_ep
#else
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
#include <vector>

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
      warmTiming(), kColdSettleBytes, "matmul_nbits_fp32_wu2", nullptr, timing::NoPreparation{}, ranking);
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
    std::printf("U2_SELECTION %s\n", line.c_str());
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
// B is randint(0,4) per element, packed 4-per-byte LSB-first (byte =
// v0|v1<<2|v2<<4|v3<<6); scales are uniform(0.01,0.05); zeros (when present)
// are integers in [1,2] or fractional fp16 1.5; packed integers are roundtripped
// through the production unpacker. Dequant is
// (B - zp) * scale, default zp = 2 when zeros are absent.
// ============================================================
struct CaseData {
  std::vector<__half> A16;
  std::vector<float> A32;
  std::vector<uint8_t> Bpacked;
  std::vector<__half> scales;
  std::vector<uint8_t> zeros;
  std::vector<__half> zeros16;
  std::vector<uint8_t> zerosPacked;
  std::vector<__half> Cref16;
  std::vector<float> Cref32;
};

static void genCase(int M, int K, int N, int gs, bool zero, bool fp32,
                    unsigned seed, CaseData& out, int zp_bytes, bool packed) {
  const int num_groups_k = (K + gs - 1) / gs;

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> adist(-0.5f, 0.5f);
  std::uniform_int_distribution<int> bdist(0, 3);
  std::uniform_real_distribution<float> sdist(0.01f, 0.05f);
  std::uniform_int_distribution<int> zdist(1, 2);

  std::vector<float> A(static_cast<size_t>(M) * K);
  for (auto& v : A) v = adist(rng);

  std::vector<uint8_t> Bq(static_cast<size_t>(N) * K);
  for (auto& v : Bq) v = static_cast<uint8_t>(bdist(rng));

  std::vector<float> scalesF(static_cast<size_t>(N) * num_groups_k);
  for (auto& v : scalesF) v = sdist(rng);

  std::vector<float> zerosF;
  if (zero) {
    zerosF.resize(static_cast<size_t>(N) * num_groups_k);
    for (auto& v : zerosF) v = zp_bytes == 2 ? 1.5f : static_cast<float>(zdist(rng));
  }

  // Pack 4 values/byte, LSB-first: byte = v0 | v1<<2 | v2<<4 | v3<<6.
  const int row_bytes = K / 4;
  out.Bpacked.assign(static_cast<size_t>(N) * row_bytes, 0);
  for (int n = 0; n < N; ++n) {
    const uint8_t* row = &Bq[static_cast<size_t>(n) * K];
    uint8_t* prow = &out.Bpacked[static_cast<size_t>(n) * row_bytes];
    for (int j = 0; j < row_bytes; ++j) {
      const uint8_t v0 = row[4 * j], v1 = row[4 * j + 1];
      const uint8_t v2 = row[4 * j + 2], v3 = row[4 * j + 3];
      prow[j] = static_cast<uint8_t>(v0 | (v1 << 2) | (v2 << 4) | (v3 << 6));
    }
  }

  out.scales.resize(scalesF.size());
  for (size_t i = 0; i < scalesF.size(); ++i) out.scales[i] = float_to_half(scalesF[i]);
  if (zero) {
    out.zeros.resize(zerosF.size());
    for (size_t i = 0; i < zerosF.size(); ++i) out.zeros[i] = static_cast<uint8_t>(zerosF[i]);
    if (zp_bytes == 2) {
      out.zeros16.resize(zerosF.size());
      for (size_t i = 0; i < zerosF.size(); ++i) out.zeros16[i] = float_to_half(zerosF[i]);
    }
    if (packed) {
      const int zrow = (num_groups_k + 3) / 4;
      out.zerosPacked.assign(static_cast<size_t>(N) * zrow, 0);
      for (int n = 0; n < N; ++n)
        for (int g = 0; g < num_groups_k; ++g)
          out.zerosPacked[static_cast<size_t>(n) * zrow + g / 4] |=
              out.zeros[static_cast<size_t>(n) * num_groups_k + g] << (2 * (g % 4));
    }
  }

  // Threaded over N (each output column is independent) so the wider M/K/N
  // shapes in the coverage sweep (buildCases() below) stay inside the shared
  // ~30 min tier3 budget across all UT leaves -- see unit_test/GUIDELINES.md
  // "Shape coverage".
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
          const float zp = zero ? zrow[g] : 2.0f;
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

namespace sweep {

// tier3: M in {1,16,64,128,512} (decode through several prefill points)
// round-robined -- not a full M x KN cross -- across 4 representative
// real-model (K,N) layer families: FFN gate/up-proj, attn-proj (K=2880
// exercises the group_size zero-padding path: not a multiple of 64/128), FFN
// down-proj, and a square o-proj/attn-combine shape. M=1 (decode, cheap)
// touches all 4 families; M=16/128 touch gate/up-proj + attn-proj; M=64/512
// touch down-proj + o-proj -- every M value and every (K,N) family appears at
// least once without paying for the full M x KN cross (which would multiply
// the already-6x categorical cross in buildCases() to 120 cases/leaf).
struct Shape { int M, K, N; };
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
static constexpr bool kFp32 = true;

struct Case {
  int M, K, N, gs;
  bool zero, fp32;
  int zp_bytes = 1;
  bool packed = false;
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
  char timing_shape[96];
  std::snprintf(timing_shape, sizeof(timing_shape), "M%d_N%d_K%d_gs%d%s",
                c.M, c.N, c.K, c.gs, !c.zero ? "_noz" : c.zp_bytes == 2 ? "_zp16" : c.packed ? "_zppacked" : "");
  hipdnn_ep_test::timing::CaseScope timing_case("matmul_nbits/Xfp32_Wu2_Yfp32", timing_shape, "hip_matmul_nbits");
  const UtNbitsShape rank_shape{c.M, c.N, c.K, 2, c.gs, c.zero ? 1 : 0, c.zp_bytes};
  if (rank_row && std::getenv("HIPDNN_UT_RANK_CATALOG")) {
#ifdef HIPDNN_UT_RANK_NBITS_ADAPTER
    hipdnn_ep_test::timing::printNbitsCatalog(rank_shape);
    return true;
#else
    throw std::runtime_error("UT rank: MatMulNBits catalog requires standalone RANK=1 build");
#endif
  }
  CaseData d;
  genCase(c.M, c.K, c.N, c.gs, c.zero, c.fp32, /*seed=*/1000u + idx, d, c.zp_bytes, c.packed);

  const size_t countA = static_cast<size_t>(c.M) * c.K;
  const size_t countC = static_cast<size_t>(c.M) * c.N;
  const size_t elem = c.fp32 ? 4 : 2;

  hipdnn_ep_test::GpuExecutionScope gpu_execution([] { HIP_CHECK(hipDeviceSynchronize()); });
  void *dA = nullptr, *dC = nullptr;
  __half* dS = nullptr;
  void* dZ = nullptr;
  uint8_t* dZPacked = nullptr;
  uint8_t* dB = nullptr;
  hipStream_t stream = nullptr;
  // This guard is destroyed before gpu_execution on ordinary return and C++
  // rank exceptions. Cold rotation objects, declared later, are freed first.
  struct DeviceCleanup {
    void *&a, *&c, *&z;
    __half*& scales;
    uint8_t *&b, *&packed_z;
    hipStream_t& stream;
    ~DeviceCleanup() {
      if (stream) (void)hipStreamSynchronize(stream);
      if (a) (void)hipFree(a);
      if (b) (void)hipFree(b);
      if (scales) (void)hipFree(scales);
      if (z) (void)hipFree(z);
      if (packed_z) (void)hipFree(packed_z);
      if (c) (void)hipFree(c);
      if (stream) (void)hipStreamDestroy(stream);
    }
  } cleanup{dA, dC, dZ, dS, dB, dZPacked, stream};
  HIP_CHECK(hipMalloc(&dA, countA * elem));
  HIP_CHECK(hipMalloc(&dB, d.Bpacked.size()));
  HIP_CHECK(hipMalloc(&dS, d.scales.size() * sizeof(__half)));
  const size_t zero_bytes = c.zero ? d.zeros.size() * c.zp_bytes : 0;
  if (c.zero) HIP_CHECK(hipMalloc(&dZ, zero_bytes));
  HIP_CHECK(hipMalloc(&dC, countC * elem));
  HIP_CHECK(hipMemcpy(dA, c.fp32 ? (void*)d.A32.data() : (void*)d.A16.data(),
                      countA * elem, hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dB, d.Bpacked.data(), d.Bpacked.size(), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dS, d.scales.data(), d.scales.size() * sizeof(__half), hipMemcpyHostToDevice));
  if (c.zero && !c.packed)
    HIP_CHECK(hipMemcpy(dZ, c.zp_bytes == 2 ? static_cast<void*>(d.zeros16.data())
                                         : static_cast<void*>(d.zeros.data()), zero_bytes, hipMemcpyHostToDevice));
  if (c.zero && c.packed) {
    HIP_CHECK(hipMalloc(&dZPacked, d.zerosPacked.size()));
    HIP_CHECK(hipMemcpy(dZPacked, d.zerosPacked.data(), d.zerosPacked.size(), hipMemcpyHostToDevice));
    HIP_CHECK(static_cast<hipError_t>(
        hip_matmul_nbits_unpack_zp_u8_2bit(nullptr, dZPacked, dZ, c.N, (c.K + c.gs - 1) / c.gs)));
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<uint8_t> unpacked(d.zeros.size());
    HIP_CHECK(hipMemcpy(unpacked.data(), dZ, unpacked.size(), hipMemcpyDeviceToHost));
    if (unpacked != d.zeros) throw std::runtime_error("u2 packed zero-point roundtrip FAIL");
    std::printf("U2_ZP_UNPACK PASS bytes=%zu\n", unpacked.size());
  }
  HIP_CHECK(hipMemset(dC, 0, countC * elem));

  HIP_CHECK(hipStreamCreate(&stream));
  auto launch = [&]() {
    // Match the runtime wrapper: packed integer ZP is unpacked once; fp16
    // fractional ZP is passed directly without integer rounding.
    return hip_matmul_nbits(stream, dA, dB, dS, c.zero ? (c.packed ? dZPacked : dZ) : nullptr,
                            nullptr, dC, c.M, c.N, c.K, /*batch_count=*/1,
                            /*bits=*/2, c.gs, static_cast<int>(elem),
                            /*zp_elem_size=*/c.zp_bytes, c.packed ? dZ : nullptr, nullptr);
  };

  int status = 0;
  char tune_key[64];
  std::snprintf(tune_key, sizeof(tune_key), "%dx%dx%d_gs%d_%s", c.M, c.N, c.K,
                c.gs, !c.zero ? "noz" : c.zp_bytes == 2 ? "zp16" : c.packed ? "zppacked" : "z");
  const std::string selected_config = capture_selected_config(tune_key, [&] {
    for (int w = 0; w < 3; ++w) status = launch();
    HIP_CHECK(hipStreamSynchronize(stream));
  });

  if (rank_row) {
#ifndef HIPDNN_UT_RANK_NBITS_ADAPTER
    throw std::runtime_error("UT rank: MatMulNBits requires standalone RANK=1 build");
#else
    if (status != 0) throw std::runtime_error("UT rank: no-LUT default launch failed");
    const hipdnn_ep_test::ColdCopies weights(
        {{dB, d.Bpacked.size()}, {dS, d.scales.size() * sizeof(__half)},
         {dZ, zero_bytes}});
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
      return hip_matmul_nbits(stream, dA, weights.part(i, 0), weights.part(i, 1),
                       c.zero ? (c.packed ? dZPacked : weights.part(i, 2)) : nullptr, nullptr, dC, c.M,
                       c.N, c.K, /*batch_count=*/1, /*bits=*/2, c.gs,
                       static_cast<int>(elem), /*zp_elem_size=*/c.zp_bytes,
                       c.packed ? weights.part(i, 2) : nullptr, nullptr);
    }, &options);
    return true;
#endif
  }

  double avg_ms = 0.0;
  if (status == 0) {
    constexpr int kIters = 20;
    // The weight side is what a model streams from DRAM; the activation and
    // the output stay single, as they do in a model.
    const hipdnn_ep_test::ColdCopies weights(
        {{dB, d.Bpacked.size()},
         {dS, d.scales.size() * sizeof(__half)},
         {dZ, zero_bytes}});
    avg_ms = hipdnn_ep_test::rotatedMeanMs(stream, kIters, weights, [&](int i) {
      return hip_matmul_nbits(stream, dA, weights.part(i, 0), weights.part(i, 1),
                       c.zero ? (c.packed ? dZPacked : weights.part(i, 2)) : nullptr, nullptr, dC, c.M,
                       c.N, c.K, /*batch_count=*/1, /*bits=*/2, c.gs,
                       static_cast<int>(elem), /*zp_elem_size=*/c.zp_bytes,
                       c.packed ? weights.part(i, 2) : nullptr, nullptr);
    });
  }

  bool pass = (status == 0);
  double rel_l2 = 0.0;
  if (status == 0) {
    std::vector<uint8_t> raw(countC * elem);
    HIP_CHECK(hipMemcpy(raw.data(), dC, countC * elem, hipMemcpyDeviceToHost));
    uint64_t fingerprint = 14695981039346656037ull;
    for (uint8_t byte : raw) { fingerprint ^= byte; fingerprint *= 1099511628211ull; }
    std::printf("U2_OUTPUT {\"shape\":\"%s\",\"fnv1a64\":\"%016llx\",\"bytes\":%zu}\n",
                timing_shape, static_cast<unsigned long long>(fingerprint), raw.size());
    double ssd = 0.0, ssr = 0.0;
    int errors = 0;
    for (size_t i = 0; i < countC; ++i) {
      const float gpu_val = c.fp32 ? reinterpret_cast<float*>(raw.data())[i]
                                    : half_to_float(reinterpret_cast<__half*>(raw.data())[i]);
      const float ref_val = c.fp32 ? d.Cref32[i] : half_to_float(d.Cref16[i]);
      const float diff = std::fabs(gpu_val - ref_val);
      const float tol = std::fabs(ref_val) * 0.05f + 0.1f;
      if (!(diff <= tol)) ++errors;
      ssd += (double)diff * diff;
      ssr += (double)ref_val * ref_val;
    }
    rel_l2 = ssr > 0.0 ? std::sqrt(ssd / ssr) : std::sqrt(ssd);
    pass = (errors == 0);
  }

  std::printf("  M=%d N=%d K=%d gs=%d zero=%d dtype=%s  status=%d  %.4f ms  relL2=%.3e  %s\n",
              c.M, c.N, c.K, c.gs, c.zero, c.fp32 ? "fp32" : "fp16", status,
              avg_ms, rel_l2, pass ? "PASS" : "*** FAIL ***");

  {
    using namespace hipdnn_ep_test;
    CsvWriter csv;
    char shape_buf[96];
    std::snprintf(shape_buf, sizeof(shape_buf), "M%d_N%d_K%d_gs%d%s", c.M, c.N,
                 c.K, c.gs, !c.zero ? "_noz" : c.zp_bytes == 2 ? "_zp16" : c.packed ? "_zppacked" : "");
    CsvRow row;
    row.shape = shape_buf;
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
  std::printf("coverage=%d -> running %zu matmul_nbits_u2 cases (3 group_size "
             "x 2 zero-points x typical shapes)\n",
             coverage_tier, cases.size());
  int fail = 0;
  for (size_t i = 0; i < cases.size(); ++i)
    if (!runOne(cases[i], static_cast<int>(i))) ++fail;
  std::printf("\nCoverage sweep done: %zu cases, %d failed\n", cases.size(), fail);
  std::printf("%s\n", fail == 0 ? "ALL PASS" : "SOME FAILED");
  return fail == 0 ? 0 : 1;
}

}  // namespace sweep

static int runCustom(int M, int N, int K, int gs, bool zero, int zp_bytes, bool packed) {
  return sweep::runOne({M, K, N, gs, zero, sweep::kFp32, zp_bytes, packed}, /*idx=*/0) ? 0 : 1;
}

int main(int argc, char* argv[]) {
  const char* cases_path = nullptr;
  for (int i = 1; i + 1 < argc; ++i)
    if (std::strcmp(argv[i], "--cases") == 0) cases_path = argv[++i];
  const bool ranking = hipdnn_ep_test::timing::rankRequested();
  if (cases_path && ranking) {
    std::fprintf(stderr, "--cases and HIPDNN_UT_RANK are mutually exclusive\n"); return 2;
  }
  if (ranking || cases_path) {
    try {
      const auto rows = hipdnn_ep_test::timing::readRankRows("matmul_nbits/Xfp32_Wu2_Yfp32", cases_path);
      for (size_t i = 0; i < rows.size(); ++i) {
        int m = 0, n = 0, k = 0, gs = 0, end = 0;
        if (std::sscanf(rows[i].shape.c_str(), "M%d_N%d_K%d_gs%d%n", &m, &n, &k, &gs, &end) != 4 ||
            m <= 0 || n <= 0 || k <= 0 || gs <= 0 ||
            (rows[i].shape.substr(end) != "" && rows[i].shape.substr(end) != "_noz" &&
             rows[i].shape.substr(end) != "_zp16" && rows[i].shape.substr(end) != "_zppacked"))
          throw std::invalid_argument("UT rank: malformed MatMulNBits shape");
        if (!sweep::runOne({m, k, n, gs, rows[i].shape.substr(end) != "_noz", sweep::kFp32,
                            rows[i].shape.substr(end) == "_zp16" ? 2 : 1,
                            rows[i].shape.substr(end) == "_zppacked"},
                           static_cast<int>(i), ranking ? &rows[i] : nullptr)) return 1;
      }
      HIP_CHECK(hipDeviceSynchronize());
      return 0;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "UT rank: %s\n", error.what()); return 1;
    }
  }
  hipdnn_ep_test::timing::printTimingMode();
  std::printf("custom_kernels MatMulNBits bits=2 (uint2, 4-per-byte packed) Verification, fp32 activations\n");
  std::printf("===========================================================================================\n");

  hipDeviceProp_t prop;
  HIP_CHECK(hipGetDeviceProperties(&prop, 0));
  std::printf("GPU: %s (arch: %s)\n", prop.name, prop.gcnArchName);

  int M = 0, N = 0, K = 0;
  int gs = 128;
  bool no_zeros = false;
  int zp_bytes = 1;
  bool packed = false;
  bool have_custom = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--no-zeros") no_zeros = true;
    else if (a == "--zp-format" && i + 1 < argc) {
      const std::string format = argv[++i];
      if (format != "raw" && format != "packed" && format != "fp16") {
        std::fprintf(stderr, "--zp-format must be raw, packed or fp16\n"); return 2;
      }
      zp_bytes = format == "fp16" ? 2 : 1; packed = format == "packed";
    }
    else if (a == "--group-size" && i + 1 < argc) gs = std::atoi(argv[++i]);
    else if (sscanf(argv[i], "%dx%dx%d", &M, &K, &N) == 3) have_custom = true;
  }

  if (have_custom)
    return runCustom(M, N, K, gs, !no_zeros, zp_bytes, packed);

  const int tier = hipdnn_ep_test::resolveCoverageTier(argc, argv);
  return sweep::run(tier);
}
