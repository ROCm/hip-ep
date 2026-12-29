/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// ============================================================
// custom_kernels GQA flash *prefill* (TTFT) test + benchmark.
//
// Verifies the FA-2 WMMA prefill kernels that gqa.cpp routes to on the
// fused-prefill fast path:
//   v6x  (d == 64: gpt-oss / llama-3.2 geometry; d == 96: Phi-3-mini;
//         d == 128: llama / qwen geometry; any heads-per-group, with and
//         without a window)
//   v8x  (d == 256: Qwen3.x / Gemma-3 geometry)
// against a CPU fp32 causal-attention reference (correctness) and reports the
// per-prefill latency (the quantity that bounds TTFT).
//
// LUT (`make lut`, -DHIPDNN_LUT_LINKED_EXTERNALLY=1): each case resolves the
// offline table then dispatches hip_gqa_flash_prefill_v3_configured — the
// same host resolve + configured-kernel path as production real/gqa.cpp.
// Default `make test` is unchanged (unified hip_gqa_flash_prefill, online tune).
//
// Layout matches the EP fused-prefill call site (gqa.cpp): Q is BSHD
// [B,sq,Hq,d]; K/V cache is BNSD [B,G,max_seq,d]; O is BSHD [B,sq,Hq,d].
// Pure prefill: past_len = 0, total_seq = sq. Self-contained random inputs.
// ============================================================

#include "../../../common/ut_gpu_execution_scope.h"
#include "../../../common/ut_gqa_rank_input.h"
#include "gqa_prefill_config.h"
#include <hip/hip_runtime.h>
#include "../../../common/hip_adaptive_timing.h"
#include "../../../common/ut_gqa_input_binding.h"
#ifdef HIPDNN_UT_GPU_PHASE_HEADER
#include HIPDNN_UT_GPU_PHASE_HEADER
#elif !defined(HIPDNN_UT_GPU_PHASE_LINKED)
namespace hipdnn_ep_test {
struct GpuPhase { void begin() {} void finish(bool = false) {} void timingBegin() {} void timingEnd() {} };
}
#endif

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <thread>
#include <vector>
#include <string>

#include <functional>

// ---- Tiny inline coverage-tier resolver + CSV writer (replaces
// unit_test/common/coverage.h + csv_writer.h) ----
// Model: categorical situations (D dispatch v6x/v8x, sink modes, window
// on/off, chunked-prefill past>0, the d128-must-decline case) are covered by
// every case in `cases[]` below regardless of tier; COVERAGE only picks how
// many of those (categorical, typical-shape) rows run, via a fixed index
// subset per tier (not a blind cross product).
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
  uint64_t timing_record_id = 0;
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
    timing::emitCsvBinding(r.shape, r.config, r.verdict, r.rel_l2, r.time_ms,
                           r.timing_record_id);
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

// `name` in this executable's directory. The capture file must not follow the
// working directory: started anywhere but the leaf directory, a relative
// "out/..." names a folder that is not there, freopen() fails and leaves
// stderr closed, and the next diagnostic ends the process with 0xC0000409
// before it prints anything.
inline std::string besideExe(const std::string& name) {
  char* exe = nullptr;
  if (_get_pgmptr(&exe) != 0 || !exe) return name;
  const std::string path(exe);
  const size_t slash = path.find_last_of("\\/");
  return slash == std::string::npos ? name : path.substr(0, slash + 1) + name;
}

// Runs `fn` with `env_var=1` and returns the stderr lines it produced: the op's
// own diagnostics, which it prints while that variable is set. The kernels log
// from custom_kernels_<arch>.dll, which links its own static CRT: its stderr is
// the handle this process started with, so freopen() here would not move it.
// hipdnn-kernel-ut.exe starts each leaf with stderr on the file named in
// HIPDNN_KERNEL_UT_STDERR, and this reads back what `fn` appended. Started any
// other way, the leaf falls back to freopen() on `tmp_name` beside the
// executable, which captures the kernels only when they are linked into this
// executable (the local make build).
inline std::vector<std::string> captureLogLines(
    const char* env_var, const std::string& tmp_name,
    const std::function<void()>& fn) {
  // Normal measurements leave production configuration logging disabled.
  // A separate diagnostic process observes routes without poisoning timing.
  if (!std::getenv("HIPDNN_UT_GQA_DIAGNOSTIC")) { fn(); return {}; }
  if (!env_var) { fn(); return {}; }
  const char* leaf_stderr = std::getenv("HIPDNN_KERNEL_UT_STDERR");
  const bool redirect = !leaf_stderr || !leaf_stderr[0];
  const std::string path = redirect ? besideExe(tmp_name) : leaf_stderr;
  std::streamoff start = 0;
  _putenv_s(env_var, "1");
  std::fflush(stderr);
  if (redirect) {
    if (!std::freopen(path.c_str(), "w", stderr)) {
      std::freopen("CON", "w", stderr);  // the failed freopen closed it
      fn();
      _putenv_s(env_var, "");
      return {};
    }
  } else {
    std::ifstream log(path, std::ios::binary | std::ios::ate);
    if (log) start = log.tellg();
  }
  fn();
  std::fflush(stderr);
  if (redirect) std::freopen("CON", "w", stderr);
  _putenv_s(env_var, "");

  std::vector<std::string> lines;
  {
    // Scoped so the stream is closed before the remove below; Windows refuses
    // to delete a file that is still open.
    std::ifstream in(path, std::ios::binary);
    in.seekg(start);
    for (std::string line; std::getline(in, line);) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      lines.push_back(line);
    }
  }
  if (redirect) std::remove(path.c_str());
  return lines;
}
}  // namespace hipdnn_ep_test

// ---- Cold-cache timing ----
// In a model, a layer's KV cache is read once per step and the rest of the
// model streams through the GPU caches before it is read again, so every
// launch reads it from DRAM. Back-to-back launches on one cache find it in
// L2 / the Infinity Cache instead, and flushing the caches between launches
// does not restore DRAM reads either: a read-only flush leaves the reused lines
// resident, and a write flush leaves dirty lines for the timed launch to write
// back. So the timed launches rotate over copies of the KV cache, back to back,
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
// Rows below the first attended one that a kernel may still load as part of a
// tile; the copies carry them so those loads stay inside the copy.
constexpr int kColdRowMargin = 64;

inline bool warmTiming() {
  const char* v = std::getenv("HIPDNN_KERNEL_UT_WARM");
  return v && v[0] == '1';
}

// Copies of a K and a V cache laid out [planes, rows, row_bytes], of which a
// launch reads rows [lo, hi) of every plane. Copy c keeps those rows
// farther into each plane of a bank with the ORIGINAL cache plane stride.
// Slots hold the attended row span, including the existing tile margin; when
// another slot cannot fit inside that capacity, a new bank holds it. A launch
// on copy c passes k(c), v(c) and the original rows() as max_seq. Rotation must
// not replace a model's cache capacity with the number of copied rows.
class ColdKvCopies {
 public:
  ColdKvCopies(const void* k, const void* v, int planes, int rows,
               size_t row_bytes, int lo, int hi)
      : k_(k), v_(v), rows_(rows), row_bytes_(row_bytes) {
    lo = std::max(0, lo - kColdRowMargin);
    span_ = hi - lo;
    bytes_ = 2 * static_cast<size_t>(planes) * span_ * row_bytes;
    if (warmTiming() || bytes_ == 0) return;
    const int n = 1 + static_cast<int>(std::min<size_t>(
                          kColdMaxCopies - 1,
                          (kColdRotationBytes + bytes_ - 1) / bytes_));
    copies_per_bank_ = 1 + (rows - hi) / span_;
    const int banks = (n + copies_per_bank_ - 1) / copies_per_bank_;
    bank_bytes_ = static_cast<size_t>(planes) * rows * row_bytes;
    const size_t buf_bytes = static_cast<size_t>(banks) * bank_bytes_;
    if (hipMalloc(&kbuf_, buf_bytes) != hipSuccess ||
        hipMalloc(&vbuf_, buf_bytes) != hipSuccess) {
      std::fprintf(stderr, "cold-cache copies do not fit; timing on warm caches\n");
      release();
      return;
    }
    (void)hipMemset(kbuf_, 0, buf_bytes);
    (void)hipMemset(vbuf_, 0, buf_bytes);
    // Fill each bank from the original cache, then double the populated slots
    // within it. Every 2D copy and every timed launch keeps that same pitch.
    const size_t pitch = static_cast<size_t>(rows) * row_bytes;
    const size_t off = static_cast<size_t>(lo) * row_bytes;
    const size_t span_bytes = static_cast<size_t>(span_) * row_bytes;
    for (int bank = 0; bank < banks; ++bank) {
      const size_t base = static_cast<size_t>(bank) * bank_bytes_ + off;
      const int slots = std::min(copies_per_bank_, n - bank * copies_per_bank_);
      (void)hipMemcpy2D(kbuf_ + base, pitch, static_cast<const char*>(k) + off,
                        pitch, span_bytes, planes, hipMemcpyDeviceToDevice);
      (void)hipMemcpy2D(vbuf_ + base, pitch, static_cast<const char*>(v) + off,
                        pitch, span_bytes, planes, hipMemcpyDeviceToDevice);
      for (int filled = 1; filled < slots;) {
        const int more = std::min(filled, slots - filled);
        (void)hipMemcpy2D(kbuf_ + base + filled * span_bytes, pitch,
                          kbuf_ + base, pitch, more * span_bytes, planes,
                          hipMemcpyDeviceToDevice);
        (void)hipMemcpy2D(vbuf_ + base + filled * span_bytes, pitch,
                          vbuf_ + base, pitch, more * span_bytes, planes,
                          hipMemcpyDeviceToDevice);
        filled += more;
      }
    }
    count_ = n;
    std::printf("GQA_KV_ROTATION capacity=%d planes=%d span=%d copies=%d "
                "copies_per_bank=%d banks=%d allocated_bytes=%zu\n",
                rows_, planes, span_, count_, copies_per_bank_, banks,
                2 * buf_bytes);
  }
  ~ColdKvCopies() { release(); }
  ColdKvCopies(const ColdKvCopies&) = delete;
  ColdKvCopies& operator=(const ColdKvCopies&) = delete;

  int count() const { return count_; }
  size_t bytes() const { return bytes_; }
  int rows() const { return rows_; }
  const void* k(int c) const { return kbuf_ ? kbuf_ + offset(c) : k_; }
  const void* v(int c) const { return vbuf_ ? vbuf_ + offset(c) : v_; }

 private:
  size_t offset(int c) const {
    return static_cast<size_t>(c / copies_per_bank_) * bank_bytes_ +
           static_cast<size_t>(c % copies_per_bank_) * span_ * row_bytes_;
  }
  void release() {
    if (kbuf_) (void)hipFree(kbuf_);
    if (vbuf_) (void)hipFree(vbuf_);
    kbuf_ = vbuf_ = nullptr;
  }

  const void* k_;
  const void* v_;
  int rows_;
  size_t row_bytes_;
  int span_ = 0;
  size_t bytes_ = 0;
  size_t bank_bytes_ = 0;
  int copies_per_bank_ = 1;
  int count_ = 1;
  char* kbuf_ = nullptr;
  char* vbuf_ = nullptr;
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
double rotatedMeanMs(hipStream_t stream, int /*legacy_iters*/, const ColdKvCopies& copies,
                     Launch&& launch, const char* complete_entry = nullptr,
                     const timing::RankOptions* ranking = nullptr) {
  return timing::adaptiveRotatedMeanMs(
      stream, copies, launch, holdReleaseFlag(),
      [&](const int* flag) { holdStreamKernel<<<1, 1, 0, stream>>>(flag); },
      warmTiming(), kColdSettleBytes, "gqa_prefill_xfp16_wfp16_yfp16", complete_entry, timing::NoPreparation{}, ranking);
}
}  // namespace hipdnn_ep_test

static bool kernel_ut_lookup_mode() {
  const char* mode = std::getenv("HIPDNN_KERNEL_UT_MODE");
  return !mode || std::strcmp(mode, "autotune") != 0;
}

#ifdef HIPDNN_LUT_LINKED_EXTERNALLY
#include "gqa_autotune.h"
#ifndef HIPDNN_KERNEL_UT_LINKS_SHARED_KERNELS
// One-line C23 #embed of the real LUT .fb -- HIPDNN_LUT_FB is defined by a
// tiny Makefile-generated header (a plain #define, not a data file) so the
// path never has to survive hipcc's Windows -D quoting (which mangles
// embedded quote characters).
#include "lut_fb_path.h"
static const unsigned char kLutBlob0[] = {
#embed HIPDNN_LUT_FB
};
extern "C" const unsigned char* const kGqaLutBlobs[1]   = { kLutBlob0 };
extern "C" const size_t               kGqaLutBlobSizes[1] = { sizeof(kLutBlob0) };
extern "C" const size_t               kGqaLutBlobCount    = 1;
#endif  // HIPDNN_KERNEL_UT_LINKS_SHARED_KERNELS
#endif

// Unified entry the runtime (gqa.cpp) actually calls -- picks v6x/v8x by head dim.
extern "C" int hip_gqa_flash_prefill_v2(
    void* stream, const void* Q, const void* Kcache, const void* Vcache,
    void* O, int B, int Hq, int G, int sq, int skv, int d, int max_seq,
    int past_len, float scale);

// Wide entry: same as v2 plus attention sinks / smooth softmax and a sliding
// window.
extern "C" int hip_gqa_flash_prefill(
    void* stream, const void* Q, const void* Kcache, const void* Vcache,
    void* O, int B, int Hq, int G, int sq, int skv, int d, int max_seq,
    int past_len, float scale, int local_window_size, const void* head_sink,
    int num_heads, int smooth_softmax, const void* key_bias,
    int key_bias_stride);

extern "C" int hip_gqa_flash_prefill_v3_configured(
    void* stream_ptr,
    const void* Q, const void* Kcache, const void* Vcache, void* O,
    int B, int Hq, int G, int sq, int skv, int d, int max_seq, int past_len,
    float scale, int local_window_size, const void* head_sink,
    int num_heads, int smooth_softmax,
    int hb, int qw, int mt, int bkv, int nd,
    const void* key_bias, int key_bias_stride);

extern "C" int hip_gqa_prefill_workspace_size_v2(int B, int H, int d, int sq,
    int capacity, int window, size_t* bytes);
extern "C" int hip_gqa_flash_prefill_configured_v2(void* stream, const void* Q,
    const void* K, const void* V, void* O, void* workspace, size_t workspace_bytes,
    int B, int H, int G, int sq, int skv, int d, int capacity, int past, float scale,
    int window, const hip_gqa_prefill_config_v2* config, size_t config_size);
extern "C" int hip_gqa_flash_prefill_online_v2(void* stream, const void* Q,
    const void* K, const void* V, void* O, void* workspace, size_t workspace_bytes,
    int B, int H, int G, int sq, int skv, int d, int capacity, int past, float scale,
    int window, hip_gqa_prefill_config_v2* selected, size_t selected_size);

#ifdef HIPDNN_LUT_LINKED_EXTERNALLY
#include "gqa_autotune.h"



static void* gqa_policy() {
  static void* p = hip_gqa_autotune_create(nullptr);
  return p;
}

// Mirrors real/gqa.cpp: v8x at d256, v6x otherwise.
static hipdnn_ep::GqaPrefillVariant prefill_variant(int d) {
  return d == 256 ? hipdnn_ep::GqaPrefillVariant::V8x
                  : hipdnn_ep::GqaPrefillVariant::V6x;
}
#endif

#define HIP_CHECK(expr)                                                        \
  do {                                                                         \
    hipError_t _e = (expr);                                                    \
    if (_e != hipSuccess) {                                                    \
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(_e),        \
              __FILE__, __LINE__);                                             \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

// Sink handling, matching softmax_f32_to_out_kernel exactly: the row max is
// taken over the scores only (the sink does NOT participate), and the sink
// contributes a single exp(s - max) term to the denominator. kSinkSmooth is the
// smooth_softmax case, i.e. a sink logit of 0 with no sink tensor.
//
// kSinkBoth sends a sink tensor AND smooth_softmax=1, which is the only
// combination the runtime ever produces: gqa.cpp derives smooth from
// (head_sink != nullptr || smooth_softmax == 1) and then passes both. head_sink
// takes precedence, so the reference folds in the per-head logit alone; a kernel
// that also added the smooth term would double-count the denominator and fail.
enum SinkMode {
  kSinkNone = 0,
  kSinkPerHead = 1,
  kSinkSmooth = 2,
  kSinkBoth = 3
};

struct Case {
  const char* name;
  int B, H, G, D, sq;
  int past;       // past_len; total_seq = past + sq. 0 = pure prefill.
  int sink_mode;  // SinkMode
  // Expect the kernel to decline (rc != 0) instead of computing. Used for the
  // shapes v3 must refuse so the runtime falls back to the decomposed path
  // rather than dropping the sink or the window.
  bool expect_reject;
  // Sliding window; <= 0 is full attention. Convention matches
  // causal_mask_kernel_impl: key k is masked when k < past_len + q - window + 1.
  int window;
  // > 0: a key_bias row per batch masks b*pad keys of batch b: the last ones
  // (right padding, so every query row keeps a real key) or, with left_pad,
  // the first ones.
  int pad;
  // Bias of a padded key. The fp16 lower bound is what the ONNX mask uses.
  float pad_value = -65504.0f;
  // Left padding leaves the first query rows of a padded batch with no real
  // key. Their output is unspecified (ONNX gives NaN), so only rows with a
  // real key are compared, and every output must be finite.
  bool left_pad = false;
  int nd = 0, hb = 0, bkv = 0;
  float scale = 0.0f;
  bool has_scale = false;
  int max_seq = 0;  // 0 keeps the existing compact-cache cases.
  int sliced = 0;
  bool slice_explicit = false;
};

// key_bias rows [B, skv]: 0 for a real key, pad_value for padding. Empty when
// the case has no padding.
static std::vector<float> make_key_bias(const Case& c, int skv) {
  if (c.pad <= 0) return {};
  std::vector<float> kb((size_t)c.B * skv, 0.0f);
  for (int b = 0; b < c.B; ++b) {
    const int n = std::min(skv, b * c.pad);
    const int k0 = c.left_pad ? 0 : skv - n;
    for (int k = k0; k < k0 + n; ++k) kb[(size_t)b * skv + k] = c.pad_value;
  }
  return kb;
}

// CPU fp32 reference: causal GQA attention. Q/O BSHD, K/V cache BNSD. O(sq^2)
// per (b,hq) -- threaded over the B*H (batch, query-head) pairs (each is
// fully independent) so the wider sq/past additions below (including the new
// sq=8192 rows) stay inside the shared ~30 min tier3 budget across all UT
// leaves. Each thread gets its own `scores` scratch buffer.
static void cpu_reference(const std::vector<float>& Q,
                          const std::vector<float>& K,
                          const std::vector<float>& V, std::vector<float>& O,
                          int B, int H, int G, int D, int sq, int max_seq,
                          int past_len, float scale, int sink_mode,
                          const std::vector<float>& sink, int window,
                          const std::vector<float>& kb) {
  const int HPG = H / G;
  const int total = past_len + sq;
  auto bhRange = [&](int idx0, int idx1) {
    std::vector<float> scores(total);
    for (int idx = idx0; idx < idx1; ++idx) {
      const int b = idx / H;
      const int hq = idx % H;
      const int hkv = hq / HPG;
      for (int s = 0; s < sq; ++s) {
        const float* q = &Q[((size_t)(b * sq + s) * H + hq) * D];
        const int kmax = past_len + s;  // causal: attend to keys 0..kmax
        const int kmin = (window > 0 && kmax - window + 1 > 0)
                             ? (kmax - window + 1)
                             : 0;
        float m = -1e30f;
        for (int k = kmin; k <= kmax; ++k) {
          const float* kp = &K[((size_t)(b * G + hkv) * max_seq + k) * D];
          float dot = 0.0f;
          for (int e = 0; e < D; ++e) dot += q[e] * kp[e];
          scores[k] = dot * scale + (kb.empty() ? 0.0f : kb[(size_t)b * total + k]);
          if (scores[k] > m) m = scores[k];
        }
        float l = 0.0f;
        for (int k = kmin; k <= kmax; ++k) {
          scores[k] = std::exp(scores[k] - m);
          l += scores[k];
        }
        if (sink_mode == kSinkPerHead || sink_mode == kSinkBoth)
          l += std::exp(sink[hq] - m);
        else if (sink_mode == kSinkSmooth)
          l += std::exp(0.0f - m);
        const float inv = (l > 0.0f) ? 1.0f / l : 0.0f;
        float* o = &O[((size_t)(b * sq + s) * H + hq) * D];
        for (int e = 0; e < D; ++e) o[e] = 0.0f;
        for (int k = kmin; k <= kmax; ++k) {
          const float* vp = &V[((size_t)(b * G + hkv) * max_seq + k) * D];
          const float w = scores[k] * inv;
          for (int e = 0; e < D; ++e) o[e] += w * vp[e];
        }
      }
    }
  };
  const int total_bh = B * H;
  const unsigned hw = std::thread::hardware_concurrency();
  const unsigned nthreads = std::min<unsigned>(hw ? hw : 4u,
                                                total_bh > 0 ? static_cast<unsigned>(total_bh) : 1u);
  if (nthreads <= 1 || total_bh < 2) {
    bhRange(0, total_bh);
  } else {
    std::vector<std::thread> pool;
    const int chunk = (total_bh + static_cast<int>(nthreads) - 1) / static_cast<int>(nthreads);
    for (unsigned t = 0; t < nthreads; ++t) {
      const int i0 = static_cast<int>(t) * chunk;
      const int i1 = std::min(total_bh, i0 + chunk);
      if (i0 >= i1) break;
      pool.emplace_back(bhRange, i0, i1);
    }
    for (auto& th : pool) th.join();
  }
}

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double d = a[i] - b[i];
    num += d * d;
    den += (double)b[i] * b[i];
  }
  return std::sqrt(num / (den + 1e-12));
}

// results.csv shape: the parameters that tell any two cases apart. The window
// and the sink/smooth modes appear only when set.
static std::string case_shape(const Case& c) {
  std::string s = "B" + std::to_string(c.B) + "_H" + std::to_string(c.H) +
                  "_G" + std::to_string(c.G) + "_D" + std::to_string(c.D) +
                  "_sq" + std::to_string(c.sq) + "_past" + std::to_string(c.past);
  if (c.window > 0) s += "_win" + std::to_string(c.window);
  if (c.sink_mode == kSinkPerHead || c.sink_mode == kSinkBoth) s += "_sink";
  if (c.sink_mode == kSinkSmooth || c.sink_mode == kSinkBoth) s += "_smooth";
  if (c.pad > 0) s += (c.left_pad ? "_lpad" : "_pad") + std::to_string(c.pad);
  if (c.pad > 0 && std::isinf(c.pad_value)) s += "_ninf";
  else if (c.pad > 0 && c.pad_value < -65504.0f) s += "_m3e38";
  if (c.max_seq > 0) s += "_cap" + std::to_string(c.max_seq);
  char scale_buf[32];
  std::snprintf(scale_buf, sizeof(scale_buf), "%.9g",
                static_cast<double>(c.has_scale ? c.scale : 1.0f / std::sqrt(static_cast<float>(c.D))));
  if (c.has_scale) s += "_scale" + std::string(scale_buf);
  return s;
}

static bool run_case(const Case& c, int iters, const hipdnn_ep_test::timing::RankRow* rank_row = nullptr) {
  hipdnn_ep_test::timing::CaseScope timing_case("gqa/prefill/Xfp16_Wfp16_Yfp16", case_shape(c), "hip_gqa_flash_prefill");
  const UtGqaShape rank_shape{c.B, c.H, c.G, c.D, c.sq, c.sq + c.past, c.window, 0, 64, c.max_seq > 0 ? c.max_seq : c.sq + c.past};
  if (rank_row && std::getenv("HIPDNN_UT_RANK_CATALOG")) {
#ifdef HIPDNN_UT_RANK_GQA_ADAPTER
    hipdnn_ep_test::timing::printGqaCatalog(rank_shape);
    return true;
#else
    throw std::runtime_error("UT rank: GQA catalog requires standalone RANK=1 build");
#endif
  }
  if (c.slice_explicit && c.nd <= 0)
    throw std::invalid_argument("--slice requires an explicit --nd/--hb/--bkv config");
  const int B = c.B, H = c.H, G = c.G, D = c.D, sq = c.sq;
  const int past_len = c.past;
  if (past_len < 0 || sq < 1 || int64_t(past_len) + sq > INT32_MAX) return false;
  const int skv = past_len + sq;   // total_seq
  const int max_seq = c.max_seq > 0 ? c.max_seq : skv;
  const float scale = c.has_scale ? c.scale : 1.0f / std::sqrt((float)D);
  if (B <= 0 || H <= 0 || G <= 0 || H % G != 0 || D <= 0 || sq <= 0 ||
      past_len < 0 || max_seq < skv || !std::isfinite(scale) || scale < 0.0f) {
    std::fprintf(stderr, "invalid GQA dimensions, cache capacity or scale\n");
    return false;
  }
  std::printf("GQA_LAYOUT B=%d H=%d G=%d D=%d sq=%d skv=%d capacity=%d "
              "scale=%.9g q=BSHD kv=BNSD causal=1\n",
              B, H, G, D, sq, skv, max_seq, static_cast<double>(scale));

  const size_t qn = (size_t)B * sq * H * D;
  const size_t kn = (size_t)B * G * max_seq * D;
  std::mt19937 rng(1234 + sq + D + past_len + c.sink_mode);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> Qf(qn), Kf(kn), Vf(kn), Oref(qn);
  for (auto& x : Qf) x = dist(rng);
  for (auto& x : Kf) x = dist(rng);
  for (auto& x : Vf) x = dist(rng);

  // gpt-oss ships sink logits around O(1); span a wider range so a sign or
  // scaling error in the log2-space conversion cannot hide. Round-trip through
  // fp16 first, because that is what the kernel reads -- otherwise the
  // comparison would charge the kernel for the host's rounding.
  std::vector<__half> sinkh(H);
  std::vector<float> sinkf(H);
  for (int h = 0; h < H; ++h) {
    sinkh[h] = __float2half(-2.0f + 4.0f * (float)h / (float)H);
    sinkf[h] = __half2float(sinkh[h]);
  }

  const std::vector<float> Kb = make_key_bias(c, skv);
  cpu_reference(Qf, Kf, Vf, Oref, B, H, G, D, sq, max_seq, past_len, scale,
                c.sink_mode, sinkf, c.window, Kb);

  std::vector<__half> Qh(qn), Kh(kn), Vh(kn);
  for (size_t i = 0; i < qn; ++i) Qh[i] = __float2half(Qf[i]);
  for (size_t i = 0; i < kn; ++i) { Kh[i] = __float2half(Kf[i]); Vh[i] = __float2half(Vf[i]); }
  gqaInputBinding(case_shape(c).c_str(), "Q_fp16", Qh);
  gqaInputBinding(case_shape(c).c_str(), "K_upload_fp16", Kh);
  gqaInputBinding(case_shape(c).c_str(), "V_upload_fp16", Vh);
  gqaInputBinding(case_shape(c).c_str(), "sink_fp16", sinkh);
  gqaInputBinding(case_shape(c).c_str(), "key_bias_fp32", Kb);

  __half *dQ, *dK, *dV, *dO, *dSink;
  hipdnn_ep_test::GpuExecutionScope gpu_execution([] { HIP_CHECK(hipDeviceSynchronize()); });
  hipdnn_ep_test::GpuPhase gpu_phase;
  gpu_phase.begin();
  HIP_CHECK(hipMalloc(&dQ, qn * sizeof(__half)));
  HIP_CHECK(hipMalloc(&dK, kn * sizeof(__half)));
  HIP_CHECK(hipMalloc(&dV, kn * sizeof(__half)));
  HIP_CHECK(hipMalloc(&dO, qn * sizeof(__half)));
  HIP_CHECK(hipMalloc(&dSink, (size_t)H * sizeof(__half)));
  HIP_CHECK(hipMemcpy(dQ, Qh.data(), qn * sizeof(__half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dK, Kh.data(), kn * sizeof(__half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dV, Vh.data(), kn * sizeof(__half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dSink, sinkh.data(), (size_t)H * sizeof(__half), hipMemcpyHostToDevice));
  // A windowed call over a separate past buffer leaves the cache rows below
  // past_len - window + 1, rounded down to 64 (window_copy_lo in gqa.cpp),
  // unwritten, so they can hold NaN. Poison them (0xFFFF is an fp16 NaN): a
  // kernel read below that bound then fails the case. The reference never
  // reads them.
  if (c.window > 0 && past_len - c.window + 1 >= 64) {
    const int unwritten = (past_len - c.window + 1) / 64 * 64;
    const size_t row_bytes = (size_t)D * sizeof(__half);
    HIP_CHECK(hipMemset2D(dK, max_seq * row_bytes, 0xFF, unwritten * row_bytes, B * G));
    HIP_CHECK(hipMemset2D(dV, max_seq * row_bytes, 0xFF, unwritten * row_bytes, B * G));
  }
  __half* dKb = nullptr;
  if (!Kb.empty()) {
    std::vector<__half> Kbh(Kb.size());
    for (size_t i = 0; i < Kb.size(); ++i) Kbh[i] = __float2half(Kb[i]);
    HIP_CHECK(hipMalloc(&dKb, Kbh.size() * sizeof(__half)));
    HIP_CHECK(hipMemcpy(dKb, Kbh.data(), Kbh.size() * sizeof(__half),
                        hipMemcpyHostToDevice));
  }
  const int kb_stride = B > 1 ? skv : 0;

  // Route through the unified entry (same path the runtime takes); it dispatches
  // v6x / v8x by head dim internally.
  const void* sink_arg =
      (c.sink_mode == kSinkPerHead || c.sink_mode == kSinkBoth)
          ? (const void*)dSink
          : nullptr;
  const int smooth_arg =
      (c.sink_mode == kSinkSmooth || c.sink_mode == kSinkBoth) ? 1 : 0;
  const int window_arg = (c.window > 0) ? c.window : -1;
  const bool use_v2 = D == 256 && !c.expect_reject && !sink_arg && !smooth_arg &&
      !dKb && std::isfinite(scale) && scale > 0.0f;
  bool use_lookup = false;
  hip_gqa_prefill_config_v2 v2_config{c.hb, 0, 0, c.bkv, c.nd, c.sliced};
#ifdef HIPDNN_LUT_LINKED_EXTERNALLY
  hipdnn_ep::GqaPrefillResult lut_res{};
  hipdnn_ep::GqaPrefillResultV2 v2_res{};
  if (kernel_ut_lookup_mode()) {
    hipdnn_ep::GqaPrefillRequest lut_req{prefill_variant(D), B, H, G, D, sq, skv,
        c.window > 0 ? c.window : 0};
    if (use_v2) {
      hip_gqa_autotune_resolve_prefill_v2(gqa_policy(), &lut_req, &v2_res);
      use_lookup = v2_res.source != hipdnn_ep::GqaTuneSource::Heuristic;
      if (c.nd == 0)
        v2_config = {v2_res.config.hb, v2_res.config.qw, v2_res.config.mt,
            v2_res.config.bkv, v2_res.config.nd, v2_res.sliced};
    } else if (hip_gqa_autotune_table_loaded()) {
      hip_gqa_autotune_resolve_prefill(gqa_policy(), &lut_req, &lut_res);
      use_lookup = true;
    }
  }
#endif
  size_t partial_bytes = 0;
  void* partial = nullptr;
  if (use_v2 && skv > 8192 &&
      (rank_row || (c.nd > 0 ? c.sliced : !use_lookup || v2_config.sliced))) {
    if (hip_gqa_prefill_workspace_size_v2(B, H, D, sq, max_seq, window_arg, &partial_bytes))
      throw std::runtime_error("GQA prefill v2 workspace dimensions rejected");
    if (partial_bytes) HIP_CHECK(hipMalloc(&partial, partial_bytes));
  } else if (c.sliced) {
    throw std::runtime_error("GQA prefill slice pin is unsupported for this class");
  }
  std::printf("GQA_WORKSPACE partial_bytes=%zu rank=%d lookup=%d sliced=%d\n",
      partial_bytes, rank_row ? 1 : 0, use_lookup ? 1 : 0, v2_config.sliced);
  const char* sink_tag = (c.sink_mode == kSinkPerHead) ? "sink"
                       : (c.sink_mode == kSinkSmooth)  ? "smooth"
                       : (c.sink_mode == kSinkBoth)    ? "both"
                                                       : "-";
  if (rank_row) {
#ifndef HIPDNN_UT_RANK_GQA_ADAPTER
    throw std::runtime_error("UT rank: GQA requires standalone RANK=1 build");
#else
    {
    const hipdnn_ep_test::ColdKvCopies rank_kv(dK, dV, B * G, max_seq,
        static_cast<size_t>(D) * sizeof(__half), c.window > 0 ? std::max(0, past_len - c.window) : 0, skv);
    UtGqaConfig selected;
    auto choose = [&](const UtGqaConfig& config) { selected = config; };
    auto rank_launch = [&](const void* k, const void* v, int rows) -> int {
      if (use_v2) {
        const hip_gqa_prefill_config_v2 config{selected.hb, selected.qw, selected.mt,
            selected.bkv, selected.nd, selected.sliced};
        return hip_gqa_flash_prefill_configured_v2(nullptr, dQ, k, v, dO,
            partial, partial_bytes, B, H, G, sq, skv, D, rows, past_len, scale,
            window_arg, &config, sizeof(config));
      }
      return hip_gqa_flash_prefill_v3_configured(nullptr, dQ, k, v, dO, B, H, G,
        sq, skv, D, rows, past_len, scale, window_arg, sink_arg, H, smooth_arg,
        selected.hb, selected.qw, selected.mt, selected.bkv, selected.nd, dKb, kb_stride);
    };
    auto validate = [&]() {
      if (rank_launch(dK, dV, max_seq)) throw std::runtime_error("UT rank: GQA candidate launch failed");
      HIP_CHECK(hipDeviceSynchronize());
      std::vector<__half> raw(qn);
      HIP_CHECK(hipMemcpy(raw.data(), dO, raw.size() * sizeof(__half), hipMemcpyDeviceToHost));
      std::vector<float> output(raw.size());
      for (size_t i = 0; i < raw.size(); ++i) output[i] = __half2float(raw[i]);
      const double error = rel_l2(output, Oref);
      if (!(error < 2e-3)) throw std::runtime_error("UT rank: GQA candidate CPU reference FAIL");
      return error;
    };
    const auto options = hipdnn_ep_test::timing::gqaRankOptions(rank_shape, *rank_row, choose, validate);
    hipdnn_ep_test::rotatedMeanMs(nullptr, 0, rank_kv, [&](int i) {
      return rank_launch(rank_kv.k(i), rank_kv.v(i), rank_kv.rows());
    }, use_v2 ? "hip_gqa_flash_prefill_configured_v2" : "hip_gqa_flash_prefill_v3_configured", &options);
    }
    hipFree(dQ); hipFree(dK); hipFree(dV); hipFree(dO); hipFree(dSink); hipFree(dKb); hipFree(partial);
    gpu_phase.finish(true);
    return true;
#endif
  }

  const char* complete_entry = use_v2 ?
      ((use_lookup || c.nd > 0) ? "hip_gqa_flash_prefill_configured_v2" : "hip_gqa_flash_prefill_online_v2") :
      ((use_lookup || c.nd > 0) ? "hip_gqa_flash_prefill_v3_configured" : "hip_gqa_flash_prefill");
  auto launch = [&](const void* k, const void* v, int kv_rows) {
    if (use_v2) {
      if (use_lookup || c.nd > 0)
        return hip_gqa_flash_prefill_configured_v2(nullptr, dQ, k, v, dO,
            partial, partial_bytes, B, H, G, sq, skv, D, kv_rows, past_len, scale,
            window_arg, &v2_config, sizeof(v2_config));
      return hip_gqa_flash_prefill_online_v2(nullptr, dQ, k, v, dO,
          partial, partial_bytes, B, H, G, sq, skv, D, kv_rows, past_len, scale,
          window_arg, &v2_config, sizeof(v2_config));
    }
    if (c.nd > 0)
      return hip_gqa_flash_prefill_v3_configured(nullptr, dQ, k, v, dO, B, H, G,
          sq, skv, D, kv_rows, past_len, scale, window_arg, sink_arg, H, smooth_arg,
          c.hb, 0, 0, c.bkv, c.nd, dKb, kb_stride);
#ifdef HIPDNN_LUT_LINKED_EXTERNALLY
    if (use_lookup)
      return hip_gqa_flash_prefill_v3_configured(nullptr, dQ, k, v, dO, B, H, G,
          sq, skv, D, kv_rows, past_len, scale, window_arg, sink_arg, H, smooth_arg,
          lut_res.config.hb, lut_res.config.qw, lut_res.config.mt,
          lut_res.config.bkv, lut_res.config.nd, dKb, kb_stride);
#endif
    return hip_gqa_flash_prefill(nullptr, dQ, k, v, dO, B, H, G, sq, skv, D,
        kv_rows, past_len, scale, window_arg, sink_arg, H, smooth_arg, dKb, kb_stride);
  };

  // Capture the selected config during the initial correctness call, then
  // leave configuration logging disabled throughout native timing.
  std::string launched_cfg;
  int rc = 0;
  if (use_v2) {
    // Versioned APIs return their actual config, so do not toggle the legacy
    // process-latched logging flag just to recover data already available.
    rc = launch(dK, dV, max_seq);
    HIP_CHECK(hipDeviceSynchronize());
  } else {
    const std::vector<std::string> lines = hipdnn_ep_test::captureLogLines(
        "HIPDNN_GQA_AUTOTUNE_LOG", "_cfg_capture.tmp", [&]() {
          // First call self-tunes (or resolves from the LUT).
          rc = launch(dK, dV, max_seq);
          HIP_CHECK(hipDeviceSynchronize());
        });
    for (const std::string& line : lines) {
      const size_t knobs = line.find("-> ");
      if (line.find("[gqa-cfg]") != std::string::npos &&
          knobs != std::string::npos)
        launched_cfg = line.substr(knobs + 3);
    }
  }
  if (use_v2 && c.nd > 0 && rc == 0) {
    std::vector<unsigned char> before(qn*sizeof(__half)),after(before.size());
    HIP_CHECK(hipMemcpy(before.data(),dO,before.size(),hipMemcpyDeviceToHost));
    auto rejected = [&](hip_gqa_prefill_config_v2 bad,void* scratch,size_t bytes,int window) {
      const int status=hip_gqa_flash_prefill_configured_v2(nullptr,dQ,dK,dV,dO,
          scratch,bytes,B,H,G,sq,skv,D,max_seq,past_len,scale,window,&bad,sizeof(bad));
      HIP_CHECK(hipDeviceSynchronize());
      HIP_CHECK(hipMemcpy(after.data(),dO,after.size(),hipMemcpyDeviceToHost));
      if(status==0||before!=after)throw std::runtime_error("versioned prefill invalid config wrote output");
    };
    auto bad=v2_config;bad.sliced=2;rejected(bad,partial,partial_bytes,window_arg);
    bad=v2_config;bad.nd=9;rejected(bad,partial,partial_bytes,window_arg);
    if(c.sliced) {
      rejected(v2_config,nullptr,0,window_arg);
      rejected(v2_config,partial,partial_bytes-1,window_arg);
      rejected(v2_config,partial,partial_bytes,1);
    }
  }
  if (c.expect_reject) {
    const bool ok = (rc != 0);
    printf("%-16s B%d H%d G%d(hpg%d) D%-3d sq=%-5d past=%-5d %-6s w=%-5d | rc=%d (expected decline)  %s\n",
           c.name, B, H, G, H / G, D, sq, past_len, sink_tag, c.window, rc,
           ok ? "PASS" : "FAIL");
    {
      // A declined combination still gets a row: results.csv is the record of
      // every case that ran, and "no config" is the expected outcome here.
      using namespace hipdnn_ep_test;
      CsvWriter csv;
      CsvRow row;
      row.shape = case_shape(c);
      row.config = "declined";
      row.verdict = ok ? "PASS" : "FAIL";
      csv.write(row);
    }
    hipFree(dQ); hipFree(dK); hipFree(dV); hipFree(dO); hipFree(dSink);
    if (dKb) hipFree(dKb);
    if (partial) hipFree(partial);
    gpu_phase.finish(true);
    return ok;
  }
  if (rc != 0) { fprintf(stderr, "%s: kernel returned %d\n", c.name, rc); return false; }

  std::vector<__half> Oh(qn);
  HIP_CHECK(hipMemcpy(Oh.data(), dO, qn * sizeof(__half), hipMemcpyDeviceToHost));
  gpu_phase.finish();
  gpu_execution.finish();
  std::vector<float> Oout(qn);
  for (size_t i = 0; i < qn; ++i) Oout[i] = __half2float(Oh[i]);
  bool finite = true;
  for (float x : Oout) finite = finite && std::isfinite(x);
  std::vector<float> cmp_out, cmp_ref;
  for (int b = 0; b < B; ++b)
    for (int s = 0; s < sq; ++s) {
      const int kmax = past_len + s;
      const int kmin = (c.window > 0 && kmax - c.window + 1 > 0)
                           ? kmax - c.window + 1
                           : 0;
      bool has_key = Kb.empty();
      for (int k = kmin; k <= kmax && !has_key; ++k)
        has_key = Kb[(size_t)b * skv + k] == 0.0f;
      if (!has_key) continue;
      const size_t row = (size_t)(b * sq + s) * H * D;
      cmp_out.insert(cmp_out.end(), Oout.begin() + row,
                     Oout.begin() + row + (size_t)H * D);
      cmp_ref.insert(cmp_ref.end(), Oref.begin() + row,
                     Oref.begin() + row + (size_t)H * D);
    }
  const double err = finite ? rel_l2(cmp_out, cmp_ref) : INFINITY;

  // The rows a launch reads: from the window's start below the first query
  // when there is a window, else every key.
  double ms = 0.0;
  const hipdnn_ep_test::timing::ResultCapture timing_capture;
  hipdnn_ep_test::GpuExecutionScope gpu_timing([] { HIP_CHECK(hipDeviceSynchronize()); });
  gpu_phase.begin();
  {
  const hipdnn_ep_test::ColdKvCopies kv(
      dK, dV, B * G, max_seq, static_cast<size_t>(D) * sizeof(__half),
      c.window > 0 ? std::max(0, past_len - c.window) : 0, skv);
  hipdnn_ep_test::captureLogLines(
      nullptr, "", [&]() {
        for (int i = 0; i < 10; ++i) launch(kv.k(0), kv.v(0), kv.rows());
        HIP_CHECK(hipDeviceSynchronize());
        gpu_phase.timingBegin();
        ms = hipdnn_ep_test::rotatedMeanMs(nullptr, iters, kv, [&](int i) {
          return launch(kv.k(i), kv.v(i), kv.rows());
        }, complete_entry);
        gpu_phase.timingEnd();
      });

  }
  hipFree(dQ); hipFree(dK); hipFree(dV); hipFree(dO); hipFree(dSink);
  if (dKb) hipFree(dKb);
    if (partial) hipFree(partial);
  gpu_phase.finish(true);
  gpu_timing.finish();

  const uint64_t timing_record_id = timing_capture.recordId(ms);
  if (c.nd > 0) {
    launched_cfg = "pin:nd=" + std::to_string(c.nd) + " hb=" + std::to_string(c.hb) + " bkv=" + std::to_string(c.bkv);
  }
  const bool pass = err < 2e-3;
  printf("%-16s B%d H%d G%d(hpg%d) D%-3d sq=%-5d past=%-5d %-6s w=%-5d | relL2=%.2e  latency=%.4f ms  %s (%s)\n",
         c.name, B, H, G, H / G, D, sq, past_len, sink_tag, c.window, err, ms,
         pass ? "PASS" : "FAIL", D == 256 ? "v8x" : "v6x");

  {
    using namespace hipdnn_ep_test;
    CsvWriter csv;
    CsvRow row;
    row.shape = case_shape(c);
    if (use_v2) {
      char config_buf[192];
      const char* source = "online";
#ifdef HIPDNN_LUT_LINKED_EXTERNALLY
      if (use_lookup) source = hipdnn_ep::gqa_tune_source_name(v2_res.source);
#endif
      std::snprintf(config_buf, sizeof(config_buf),
          "%s:hb=%d qw=%d mt=%d bkv=%d nd=%d slice=%d (%s)",
          c.nd > 0 ? "pin" : use_lookup ? "lookup" : "autotune",
          v2_config.hb, v2_config.qw, v2_config.mt, v2_config.bkv, v2_config.nd,
          v2_config.sliced, source);
      row.config = config_buf;
    } else {
#ifdef HIPDNN_LUT_LINKED_EXTERNALLY
      if (use_lookup && c.nd == 0) {
        char config_buf[128];
        std::snprintf(config_buf, sizeof(config_buf),
            "lookup:hb=%d qw=%d mt=%d bkv=%d nd=%d (%s)", lut_res.config.hb,
            lut_res.config.qw, lut_res.config.mt, lut_res.config.bkv, lut_res.config.nd,
            hipdnn_ep::gqa_tune_source_name(lut_res.source));
        row.config = config_buf;
      } else
#endif
        row.config = launched_cfg.empty() ? "unlogged" : "autotune:" + launched_cfg;
    }
    row.time_ms = ms;
    row.timing_record_id = timing_record_id;
    row.rel_l2 = err;
    row.verdict = pass ? "PASS" : "FAIL";
    csv.write(row);
  }

  return pass;
}

int main(int argc, char** argv) try {
  if (hipdnn_ep_test::timing::rankRequested()) {
    try {
      const auto rows = hipdnn_ep_test::timing::readRankRows("gqa/prefill/Xfp16_Wfp16_Yfp16");
      for (size_t i = 0; i < rows.size(); ++i) {
        std::string integer_shape = rows[i].shape;
        const size_t scale_at = integer_shape.find("_scale");
        float explicit_scale = 0.0f;
        if (scale_at != std::string::npos) {
          const std::string text = integer_shape.substr(scale_at + 6);
          char* end = nullptr;
          explicit_scale = std::strtof(text.c_str(), &end);
          if (text.empty() || *end || !std::isfinite(explicit_scale) || explicit_scale < 0.0f)
            throw std::invalid_argument("UT rank: invalid GQA scale");
          integer_shape.erase(scale_at);
        }
        const auto fields = hipdnn_ep_test::timing::rankShapeFields(integer_shape);
        auto value = [&](const char* name, int fallback = 0) {
          const auto it = fields.find(name); return it == fields.end() ? fallback : it->second;
        };
        Case c{"rank", value("B"), value("H"), value("G"), value("D"), value("sq"), value("past"), value("sink") + 2 * value("smooth"), false, value("win"), value("pad")};
        c.max_seq = value("cap");
        c.has_scale = scale_at != std::string::npos;
        c.scale = explicit_scale;
        if (c.B <= 0 || c.H <= 0 || c.G <= 0 || c.H % c.G || c.D <= 0 ||
            case_shape(c) != rows[i].shape)
          throw std::invalid_argument("UT rank: malformed or unsupported GQA shape");
        if (!run_case(c, 0, &rows[i])) return 1;
      }
      HIP_CHECK(hipDeviceSynchronize()); return 0;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "UT rank: %s\n", error.what()); return 1;
    }
  }
  hipdnn_ep_test::timing::printTimingMode();
  const int coverage_tier = hipdnn_ep_test::resolveCoverageTier(argc, argv);

  int iters = 100;
  // "custom" single-shape mode, mirroring the i8 prefill test's --h/--g/--d/--sq
  // (plus --b/--past/--window, which the i8 variant doesn't expose).
  Case single = {"custom", 1, 32, 8, 128, 512, 0, kSinkNone, false, 0};
  bool have_single = false;
  std::string only_shape;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&](int& v) { if (i + 1 < argc) v = std::atoi(argv[++i]); };
    if (!std::strcmp(argv[i], "--iters") && i + 1 < argc) iters = std::atoi(argv[++i]);
    else if (a == "--only-shape" && i + 1 < argc) only_shape = argv[++i];
    else if (a == "--b") { next(single.B); have_single = true; }
    else if (a == "--h") { next(single.H); have_single = true; }
    else if (a == "--g") { next(single.G); have_single = true; }
    else if (a == "--d") { next(single.D); have_single = true; }
    else if (a == "--sq") { next(single.sq); have_single = true; }
    else if (a == "--past") { next(single.past); have_single = true; }
    else if (a == "--window") { next(single.window); have_single = true; }
    else if (a == "--nd") { next(single.nd); have_single = true; }
    else if (a == "--hb") { next(single.hb); have_single = true; }
    else if (a == "--bkv") { next(single.bkv); have_single = true; }
    else if (a == "--slice") {
      next(single.sliced); single.slice_explicit = true; have_single = true;
      if (single.sliced < 0 || single.sliced > 1) return 1;
    }
    else if (a == "--max-seq" && i + 1 < argc) {
      next(single.max_seq);
      if (single.max_seq <= 0) { std::fprintf(stderr, "--max-seq must be positive\n"); return 1; }
      have_single = true;
    }
    else if (a == "--scale" && i + 1 < argc) {
      char* end = nullptr;
      single.scale = std::strtof(argv[++i], &end);
      if (!end || end == argv[i] || *end || !std::isfinite(single.scale) || single.scale < 0.0f) {
        std::fprintf(stderr, "--scale must be finite and non-negative\n"); return 1;
      }
      single.has_scale = true;
      have_single = true;
    }
    else if (a == "--pad") { next(single.pad); have_single = true; }
  }

  if (have_single) {
    if (!only_shape.empty()) {
      std::fprintf(stderr, "--only-shape selects a suite case; omit custom shape flags\n");
      return 1;
    }
    bool ok = run_case(single, iters);
    printf("\n%s (%d failing case(s))\n", ok ? "ALL PASS" : "SOME FAILED", ok ? 0 : 1);
    return ok ? 0 : 1;
  }

  const Case cases[] = {
      // Qwen3.6-35B-A3B text decoder: d=256, a group of 8. sq=1000 is
      // deliberately not a multiple of the 16-row Q tile or the 16-key KV
      // tile, so it exercises the partial tiles that 512 and 2048 both skip.
      {"qwen3.6-d256", 1, 16, 2, 256, 512,  0,    kSinkNone,    false, 0},
      {"qwen3.6-d256", 1, 16, 2, 256, 1000, 0,    kSinkNone,    false, 0},
      {"qwen3.6-d256", 1, 16, 2, 256, 2048, 0,    kSinkNone,    false, 0},
      // No-sink regression set (must stay as accurate as before).
      {"gpt_oss-20b",  1, 64, 8,  64, 512,  0,    kSinkNone,    false, 0},
      {"gpt_oss-20b",  1, 64, 8,  64, 2048, 0,    kSinkNone,    false, 0},
      {"llama-3.2-1b", 1, 32, 8,  64, 512,  0,    kSinkNone,    false, 0},
      {"llama-3.2-1b", 1, 32, 8,  64, 2048, 0,    kSinkNone,    false, 0},
      {"llama-3.1-8b", 1, 32, 8, 128, 512,  0,    kSinkNone,    false, 0},
      {"llama-3.1-8b", 1, 32, 8, 128, 2048, 0,    kSinkNone,    false, 0},
      // Sink set at the real gpt-oss geometry (H=64, G=8, d=64), including
      // chunked prefill (past > 0), which is what a 16k prompt actually runs.
      {"gpt_oss-sink",  1, 64, 8,  64, 512,  0,    kSinkPerHead, false, 0},
      {"gpt_oss-sink",  1, 64, 8,  64, 2048, 0,    kSinkPerHead, false, 0},
      {"gpt_oss-sink",  1, 64, 8,  64, 512,  512,  kSinkPerHead, false, 0},
      {"gpt_oss-sink",  1, 64, 8,  64, 512,  8192, kSinkPerHead, false, 0},
      {"gpt_oss-smooth",1, 64, 8,  64, 512,  0,    kSinkSmooth,  false, 0},
      {"gpt_oss-smooth",1, 64, 8,  64, 512,  512,  kSinkSmooth,  false, 0},
      // Sink tensor AND smooth_softmax=1 together. The cases above each set one
      // argument, but gqa.cpp only ever sets both at once, so without this the
      // exact combination the runtime sends is untested.
      {"gpt_oss-both",  1, 64, 8,  64, 512,  0,    kSinkBoth,    false, 0},
      {"gpt_oss-both",  1, 64, 8,  64, 512,  512,  kSinkBoth,    false, 0},
      // A sink must not silently apply at d == 128: v3 declines so the runtime
      // falls back to the decomposed path, which does implement it.
      {"llama-sink-d128",1, 32, 8, 128, 512, 0,    kSinkPerHead, true,  0},

      // Sliding window, gpt-oss geometry, window=128 as the model ships.
      // Window alone first, so a window bug cannot hide behind the sink.
      {"gpt_oss-win",   1, 64, 8,  64, 512,  0,    kSinkNone,    false, 128},
      {"gpt_oss-win",   1, 64, 8,  64, 2048, 0,    kSinkNone,    false, 128},
      // Chunked: past deeper than the window is the case where whole KV tiles
      // must be skipped rather than merely masked.
      {"gpt_oss-win",   1, 64, 8,  64, 512,  512,  kSinkNone,    false, 128},
      {"gpt_oss-win",   1, 64, 8,  64, 512,  8192, kSinkNone,    false, 128},
      // Window not aligned to any BKV (32/64), to catch an off-by-one in the
      // start-tile clamp.
      {"gpt_oss-win",   1, 64, 8,  64, 512,  1000, kSinkNone,    false, 100},
      // Window wider than the whole sequence must equal full attention.
      {"gpt_oss-win-big",1, 64, 8, 64, 512,  0,    kSinkNone,    false, 4096},
      // Window == 1 is the degenerate case: each query sees only itself.
      {"gpt_oss-win1",  1, 64, 8,  64, 512,  512,  kSinkNone,    false, 1},
      // Window together with the sink, which is what gpt-oss actually runs on
      // its 12 sliding layers.
      {"gpt_oss-win+sk",1, 64, 8,  64, 512,  0,    kSinkPerHead, false, 128},
      {"gpt_oss-win+sk",1, 64, 8,  64, 512,  8192, kSinkPerHead, false, 128},
      // The full production configuration of a gpt-oss sliding layer: window,
      // sink tensor and smooth together, deep enough to skip whole KV tiles.
      {"gpt_oss-win+bo",1, 64, 8,  64, 512,  8192, kSinkBoth,    false, 128},
      // Window at d==128 is implemented (v6x). Check relL2 like gpt_oss-win.
      {"llama-win-d128",1, 32, 8, 128, 512,  0,    kSinkNone,    false, 128},

      // ---- Widened shape coverage: short (sq=128) and long (sq=8192, pure
      // prefill) prompts, appended so the existing 0-28 indices above are
      // unchanged. sq=128 is cheap (O(sq^2) reference) so it is spread across
      // most scenario types; sq=8192 pure-prefill (past=0, so this is the
      // "long single prompt" case, distinct from the existing past=8192
      // chunked-prefill rows above which keep sq short) is expensive even
      // threaded, so only 2 representative (D=64, D=128) rows are added. ----
      {"qwen3.6-d256",   1, 16, 2, 256, 128,  0,    kSinkNone,    false, 0},
      {"gpt_oss-20b",    1, 64, 8,  64, 128,  0,    kSinkNone,    false, 0},
      {"llama-3.1-8b",   1, 32, 8, 128, 128,  0,    kSinkNone,    false, 0},
      {"gpt_oss-sink",   1, 64, 8,  64, 128,  0,    kSinkPerHead, false, 0},
      {"gpt_oss-win",    1, 64, 8,  64, 128,  0,    kSinkNone,    false, 128},
      {"gpt_oss-both",   1, 64, 8,  64, 128,  0,    kSinkBoth,    false, 0},
      {"llama-win-d128", 1, 32, 8, 128, 128,  0,    kSinkNone,    false, 128},
      {"llama-sink-d128",1, 32, 8, 128, 128,  0,    kSinkPerHead, true,  0},
      {"gpt_oss-20b",    1, 64, 8,  64, 8192, 0,    kSinkNone,    false, 0},
      {"llama-3.1-8b",   1, 32, 8, 128, 8192, 0,    kSinkNone,    false, 0},

      // ---- Prefill kernel routing, appended so indices 0-38 are unchanged.
      // v8x runs d256 and v6x every other head dim; a group that no block of
      // heads divides splits the block into Q subtiles. ----
      {"qwen3.6-d256", 1, 16, 2, 256, 512,  8192, kSinkNone,    false, 0},
      // Qwen3.8-27B: a group of 6.
      {"qwen3.8-d256", 1, 24, 4, 256, 1000, 0,    kSinkNone,    false, 0},
      {"qwen3.8-d256", 1, 24, 4, 256, 512,  8192, kSinkNone,    false, 0},
      // Qwen3 16:4 (group of 4) and a group of 2 (Gemma-3).
      {"qwen3-16:4",   1, 16, 4, 256, 1000, 0,    kSinkNone,    false, 0},
      {"gemma3-d256",  1,  8, 4, 256, 1000, 0,    kSinkNone,    false, 0},
      // There is no windowed d256 instance, so a d256 window still declines.
      {"qwen3.6-win",  1, 16, 2, 256, 512,  0,    kSinkNone,    true,  128},
      {"llama-3.1-8b", 1, 32, 8, 128, 1000, 0,    kSinkNone,    false, 0},
      {"llama-3.1-8b", 1, 32, 8, 128, 512,  8192, kSinkNone,    false, 0},
      // d == 128 groups not divisible by 4 split the block into Q subtiles.
      {"qwen3-1.7b",   1, 16, 8, 128, 1000, 0,    kSinkNone,    false, 0},
      {"llama-3.2-3b", 1, 24, 8, 128, 1000, 0,    kSinkNone,    false, 0},
      {"qwen2.5-7b",   1, 28, 4, 128, 1000, 0,    kSinkNone,    false, 0},
      {"llama-2-7b",   1, 32, 32,128, 512,  0,    kSinkNone,    false, 0},
      // Sliding window at d == 128 (Mistral-7B ships 4096), including chunks
      // past the window and a window no BKV divides.
      {"mistral-win",   1, 32, 8, 128, 512,  0,    kSinkNone,    false, 128},
      {"mistral-win",   1, 32, 8, 128, 512,  8192, kSinkNone,    false, 4096},
      {"mistral-win",   1, 32, 8, 128, 1000, 1000, kSinkNone,    false, 100},
      // With a window, a group not divisible by 4 splits the block into Q
      // subtiles, each skipping the tiles below its own window.
      {"qwen2.5-win",   1, 28, 4, 128, 512,  8192, kSinkNone,    false, 4096},
      {"qwen3-win",     1, 16, 8, 128, 1000, 1000, kSinkNone,    false, 100},

      // ---- head_dim 96 and more block splits, appended so indices 0-55 are
      // unchanged. ----
      // Phi-3-mini / Phi-3.5-mini (H32 G32 MHA, d=96). sq=1000 leaves partial
      // 16-row Q tiles and 64-key KV tiles.
      {"phi-3-mini-d96", 1, 32, 32, 96, 512,  0,    kSinkNone,    false, 0},
      {"phi-3-mini-d96", 1, 32, 32, 96, 1000, 0,    kSinkNone,    false, 0},
      {"phi-3-mini-d96", 1, 32, 32, 96, 2048, 0,    kSinkNone,    false, 0},
      {"phi-3-mini-d96", 1, 32, 32, 96, 512,  512,  kSinkNone,    false, 0},
      {"phi-3-mini-d96", 2, 32, 32, 96, 777,  1500, kSinkNone,    false, 0},
      {"gqa4-d96",       1, 32,  8, 96, 512,  0,    kSinkNone,    false, 0},
      // Phi-3-mini-4k ships a 2047-key window. First a window that never binds
      // (total_seq <= window), then binding ones: chunked past deeper than the
      // window, a window not aligned to the KV tile, and window 1.
      {"phi-3-win-d96",  1, 32, 32, 96, 2000, 0,    kSinkNone,    false, 2047},
      {"phi-3-win-d96",  1, 32, 32, 96, 1024, 2048, kSinkNone,    false, 2047},
      {"phi-3-win-d96",  1, 32, 32, 96, 512,  1000, kSinkNone,    false, 100},
      {"phi-3-win-d96",  1, 32, 32, 96, 512,  512,  kSinkNone,    false, 1},
      // d=96 sinks, with and without a window.
      {"d96-sink",       1, 32,  8, 96, 512,  0,    kSinkPerHead, false, 0},
      {"d96-sink+win",   1, 32,  8, 96, 512,  512,  kSinkBoth,    false, 128},
      {"d96-sink-mha",   1, 32, 32, 96, 1000, 300,  kSinkBoth,    false, 0},
      // A d256 group of 5, which only one head per block divides, and
      // Gemma-3 at batch 2 with a chunk.
      {"hpg5-d256",      1, 40,  8, 256, 777,  1500, kSinkNone,   false, 0},
      {"gemma3-d256",    2,  8,  4, 256, 1000, 300,  kSinkNone,   false, 0},
      // d128 at batch 2 with a chunk, and an MHA group, which splits the block
      // into Q subtiles.
      {"llama-3.1-8b",   2, 32,  8, 128, 1000, 500,  kSinkNone,   false, 0},
      {"llama-2-7b",     1, 32, 32, 128, 777,  1500, kSinkNone,   false, 0},
      // Groups of 3 and 1 split the block into Q subtiles; the sink and the
      // window have to follow each wave's own rows.
      {"hpg3-d64-both",  1, 24,  8,  64, 1000, 512,  kSinkBoth,   false, 0},
      {"mha-d64-both",   2, 16, 16,  64, 777,  300,  kSinkBoth,   false, 128},

      // ---- Per-key bias (key-padding mask), appended so indices 0-74 are
      // unchanged. Laguna-S: full layers H48 G8 (hpg6), sliding layers H72 G8
      // (hpg9) with a 512-key window; batch 2 pads batch 1. ----
      {"laguna-s-full",  1, 48,  8, 128, 1000, 0,    kSinkNone,   false, 0},
      {"laguna-s-pad",   2, 48,  8, 128, 1000, 0,    kSinkNone,   false, 0,   250},
      {"laguna-s-swa",   1, 72,  8, 128, 1000, 0,    kSinkNone,   false, 512},
      {"laguna-s-swa-pd",2, 72,  8, 128, 1000, 1000, kSinkNone,   false, 512, 300},
      // Only d128 builds a key-bias instance; the other head dims decline.
      {"pad-d64-win",    2, 64,  8,  64, 777,  0,    kSinkNone,   true,  128, 200},
      {"pad-d96",        2, 32, 32,  96, 512,  0,    kSinkNone,   true,  0,   100},
      {"pad-d256",       2, 16,  2, 256, 512,  0,    kSinkNone,   true,  0,   100},
      // Left padding with -inf: batch 1's first KV tiles are fully masked,
      // with and without a window, and from a past chunk.
      {"lpad-inf",       2, 48,  8, 128, 1000, 0,    kSinkNone,   false, 0,   250, -INFINITY, true},
      {"lpad-inf-win",   2, 72,  8, 128, 1000, 0,    kSinkNone,   false, 128, 250, -INFINITY, true},
      {"lpad-3e38-past", 2, 48,  8, 128, 777,  200,  kSinkNone,   false, 0,   300, -3.4e38f,  true},
      // Versioned shared prefill: explicit whole-group, sliced tail, windows
      // and multi-batch cases are included in all coverage tiers.
      [] {Case c{"shared-hb6",1,24,4,256,128,0,kSinkNone,false,0};
          c.nd=2;c.hb=6;c.bkv=32;c.max_seq=512;return c;}(),
      [] {Case c{"shared-slice",1,24,4,256,33,8191,kSinkNone,false,0};
          c.nd=2;c.hb=6;c.bkv=32;c.sliced=1;c.slice_explicit=true;c.max_seq=21760;return c;}(),
      [] {Case c{"shared-window1",1,16,8,256,33,997,kSinkNone,false,1};
          c.nd=2;c.hb=2;c.bkv=16;c.max_seq=1536;return c;}(),
      [] {Case c{"shared-window",1,16,8,256,65,1023,kSinkNone,false,1024};
          c.nd=2;c.hb=2;c.bkv=16;c.max_seq=1536;return c;}(),
      [] {Case c{"shared-batch",3,24,4,256,17,79,kSinkNone,false,0};
          c.nd=2;c.hb=6;c.bkv=32;c.max_seq=256;return c;}(),
  };
  const size_t kNumCases = sizeof(cases) / sizeof(cases[0]);

  // tier1 (30 rows) still touches D{64,96,128,256}, every sink_mode, window
  // on/off, window 1, a window wider than the sequence, chunked-prefill
  // (past>0), batch 2, the d128-must-decline case and 2 of the sq=128 rows
  // (the cheapest shape), plus one row per prefill route the first rows
  // miss: a d256 group of 6, a group of 2, the declined d256 window, a d128
  // group not divisible by 4 with and without a window, d128 MHA, d96
  // plain / windowed / with a sink, a d256 group of 5, a d64 group of 3,
  // d64 MHA with the sink, smooth and a window together, and the key bias
  // with and without a window, right- and -inf left-padded.
  static const size_t kTier1[] = {0,  3,  7,  9,  11, 13, 15, 17, 18, 23,
                                  24, 25, 29, 30, 40, 43, 44, 47, 50, 55,
                                  56, 64, 66, 69, 73, 74, 76, 78, 82, 83,
                                  85, 86, 87, 88, 89};
  // tier2 (~65% by case count, but includes ALL the cheap sq=128 additions
  // since they cost almost nothing -- see kTier2 vs tier3 wall time in
  // RESULT.md) still excludes the 2 new expensive sq=8192 rows (kept
  // tier3-only, a deliberate budget trade-off documented in RESULT.md).
  // The prefill routing, head_dim 96 and key bias rows (39-84) are all in
  // tier2, and so is every tier1 row.
  static const size_t kTier2[] = {0,  1,  3,  4,  6,  7,  9,  10, 11, 12,
                                  13, 14, 15, 16, 17, 18, 19, 20, 21, 23,
                                  24, 25, 26, 28, 29, 30, 31, 32, 33, 34,
                                  35, 36, 39, 40, 41, 42, 43, 44, 45, 46,
                                  47, 48, 49, 50, 51, 52, 53, 54, 55, 56,
                                  57, 58, 59, 60, 61, 62, 63, 64, 65, 66,
                                  67, 68, 69, 70, 71, 72, 73, 74, 75, 76,
                                  77, 78, 79, 80, 81, 82, 83, 84,
                                  85, 86, 87, 88, 89};
  const size_t* idxs = coverage_tier == 1 ? kTier1
                     : coverage_tier == 2 ? kTier2
                                          : nullptr;
  const size_t n_idxs = coverage_tier == 1 ? sizeof(kTier1) / sizeof(kTier1[0])
                      : coverage_tier == 2 ? sizeof(kTier2) / sizeof(kTier2[0])
                                           : kNumCases;
  printf("coverage=%d -> running %zu/%zu gqa_prefill cases\n", coverage_tier,
         n_idxs, kNumCases);

  int fails = 0;
  size_t selected = 0;
  for (size_t i = 0; i < n_idxs; ++i) {
    const Case& c = idxs ? cases[idxs[i]] : cases[i];
    if (!only_shape.empty() && case_shape(c) != only_shape) continue;
    ++selected;
    if (!run_case(c, iters)) ++fails;
  }
  if (!only_shape.empty() && selected != 1) {
    std::fprintf(stderr, "--only-shape matched %zu cases at coverage=%d\n", selected, coverage_tier);
    return 1;
  }
  printf("\n%s (%d failing case(s))\n", fails == 0 ? "ALL PASS" : "SOME FAILED", fails);
  return fails == 0 ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "GQA UT failed: %s\n", error.what());
  return 1;
}
