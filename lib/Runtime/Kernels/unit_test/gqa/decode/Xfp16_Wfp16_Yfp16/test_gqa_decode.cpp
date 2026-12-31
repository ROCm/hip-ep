/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

// ============================================================
// custom_kernels GQA flash *decode* (TPS) test + 3-column history benchmark.
//
// Verifies the SINGLE production decode kernel (hip_gqa_flash_decode) for
// correctness against a CPU fp32 reference (incl. seqlens_k / sliding-window /
// head-sink / smooth-softmax), then reports a three-column latency comparison.
//
// IMPORTANT: all three columns run on the CURRENT v2 kernel. The fixed
// columns pass an explicit config to hip_gqa_flash_decode_configured. They
// measure the value of v2's per-shape autotune RELATIVE TO fixed configs
// on the SAME kernel -- they are NOT the historical legacy code. (In
// particular fix-def8 forces the v2 kernel's WMMA path at 8 splits, whose
// absolute cost differs from the real legacy WMMA kernel; do not read it as
// "PR438".) Apples-to-apples on identical inputs:
//
//   [fix-scalar8] scalar split kernel @ 8 splits
//   [fix-def8]    default impl (WMMA@d64 / scalar else) @ 8 splits
//   [v2]          autotune (impl, split-count<=64) per shape + cache
//
// Coverage spans MHA (HpG==1) and GQA (HpG in {2,4,5,8,16}) x head_dim in
// {64,96,128,256} x context length in {512..32768}, plus gpt-oss-20b
// full/sliding (head_sink), Phi-3-mini full/sliding (d=96), a
// smooth-softmax variant and absorbed multi-head latent attention (the wide
// kernel: HpG 32 at d=320 with separate and with shared K/V buffers, HpG 20 at
// d=576 with shared ones). Pass --md to emit a Markdown table.
//
// To benchmark one build against another, add --prod-only (times just the
// autotuned config, so the fixed-config runs cannot disturb the clock state
// around it) and --only <model> (one model per process, for the same reason).
//
// Self-contained: random inputs generated in-process, no data files.
// ============================================================

#include "../../../common/ut_gpu_execution_scope.h"
#include <hip/hip_runtime.h>
#include "../../../common/hip_adaptive_timing.h"
#include "../../../common/ut_gqa_input_binding.h"
#include "../../../common/ut_gqa_rank_input.h"
#include <hip/hip_fp16.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <vector>
#include <string>
#include <sstream>

// ---- Tiny inline coverage-tier resolver (replaces unit_test/common/coverage.h) ----
// Model: categorical situations (real models, MHA/GQA head-dim geometries,
// sliding-window/head-sink/smooth-softmax) are covered by every case below
// regardless of tier; COVERAGE only picks how many of the typical context
// lengths (kLens) run.
namespace hipdnn_ep_test {
inline int resolveCoverageTier(int argc, char** argv, int default_tier = 3) {
  int tier = default_tier;
  if (const char* env = std::getenv("HIPDNN_UT_COVERAGE")) tier = std::atoi(env);
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], "--coverage") == 0 && i + 1 < argc)
      tier = std::atoi(argv[++i]);
  return tier < 1 ? 1 : (tier > 3 ? 3 : tier);
}

// Tiny out/results.csv writer (op,leaf,arch,mode,shape,config,time_ms,relL2,
// verdict), opt-in via HIPDNN_RESULTS_CSV (set by the Makefile).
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
// c * (hi - lo) rows further into each plane of a buffer whose plane stride is
// rows(), so the copies cost what a launch reads rather than the whole cache
// (a sliding window reads a small part of it). A launch on copy c passes k(c),
// v(c) and rows() in place of the cache pointers and their max_seq. When k and
// v are one buffer, the copies are too: v(c) is k(c).
class ColdKvCopies {
 public:
  ColdKvCopies(const void* k, const void* v, int planes, int rows,
               size_t row_bytes, int lo, int hi)
      : k_(k), v_(v), shared_(k == v), rows_(rows), row_bytes_(row_bytes) {
    lo = std::max(0, lo - kColdRowMargin);
    span_ = hi - lo;
    bytes_ = (shared_ ? 1 : 2) * static_cast<size_t>(planes) * span_ * row_bytes;
    if (warmTiming() || bytes_ == 0) return;
    const int n = 1 + static_cast<int>(std::min<size_t>(
                          kColdMaxCopies - 1,
                          (kColdRotationBytes + bytes_ - 1) / bytes_));
    copies_per_bank_ = 1 + (rows - hi) / span_;
    const int banks = (n + copies_per_bank_ - 1) / copies_per_bank_;
    bank_bytes_ = static_cast<size_t>(planes) * rows * row_bytes;
    const size_t buf_bytes = static_cast<size_t>(banks) * bank_bytes_;
    if (hipMalloc(&kbuf_, buf_bytes) != hipSuccess ||
        (!shared_ && hipMalloc(&vbuf_, buf_bytes) != hipSuccess)) {
      std::fprintf(stderr, "cold-cache copies do not fit; timing on warm caches\n");
      release();
      return;
    }
    (void)hipMemset(kbuf_, 0, buf_bytes);
    if (vbuf_) (void)hipMemset(vbuf_, 0, buf_bytes);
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
      if (vbuf_) (void)hipMemcpy2D(vbuf_ + base, pitch, static_cast<const char*>(v) + off,
                        pitch, span_bytes, planes, hipMemcpyDeviceToDevice);
      for (int filled = 1; filled < slots;) {
        const int more = std::min(filled, slots - filled);
        (void)hipMemcpy2D(kbuf_ + base + filled * span_bytes, pitch,
                          kbuf_ + base, pitch, more * span_bytes, planes,
                          hipMemcpyDeviceToDevice);
        if (vbuf_) (void)hipMemcpy2D(vbuf_ + base + filled * span_bytes, pitch,
                          vbuf_ + base, pitch, more * span_bytes, planes,
                          hipMemcpyDeviceToDevice);
        filled += more;
      }
    }
    count_ = n;
    std::printf("GQA_KV_ROTATION capacity=%d planes=%d span=%d copies=%d "
                "copies_per_bank=%d banks=%d allocated_bytes=%zu\n",
                rows_, planes, span_, count_, copies_per_bank_, banks,
                (shared_ ? 1 : 2) * buf_bytes);
  }
  ~ColdKvCopies() { release(); }
  ColdKvCopies(const ColdKvCopies&) = delete;
  ColdKvCopies& operator=(const ColdKvCopies&) = delete;

  int count() const { return count_; }
  size_t bytes() const { return bytes_; }
  int rows() const { return rows_; }
  const void* k(int c) const { return kbuf_ ? kbuf_ + offset(c) : k_; }
  const void* v(int c) const {
    if (shared_) return k(c);
    return vbuf_ ? vbuf_ + offset(c) : v_;
  }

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
  bool shared_;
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
      warmTiming(), kColdSettleBytes, "gqa_decode_xfp16_wfp16_yfp16", complete_entry, timing::NoPreparation{}, ranking);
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

// Launcher under test (implemented in hip/gqa_kernel.hip).
// KV-cache dtype ABI (mirrors hip_kv_dtype_t in hip_custom_kernels.h).
enum { HIP_KV_DTYPE_FP16 = 0, HIP_KV_DTYPE_INT8 = 1 };

extern "C" int hip_gqa_flash_decode(
    void* stream,
    const void* Q, const void* Kcache, const void* Vcache,
    void* O,
    void* partials_workspace,
    int B, int H, int G, int d, int skv, int max_seq, int max_splits,
    float scale,
    const void* seqlens_k,
    int local_window_size,
    const void* head_sink,
    int use_smooth_softmax,
    int kv_dtype, const void* k_scale, const void* v_scale,
    const void* key_bias, int key_bias_stride);

// Lookup-only sibling: dispatches an explicit config instead of autotuning.
// Same ABI as hip_gqa_flash_decode plus the three resolved knobs at the end.
extern "C" int hip_gqa_flash_decode_configured(
    void* stream,
    const void* Q, const void* Kcache, const void* Vcache,
    void* O,
    void* partials_workspace,
    int B, int H, int G, int d, int skv, int max_seq, int max_splits,
    float scale,
    const void* seqlens_k,
    int local_window_size,
    const void* head_sink,
    int use_smooth_softmax,
    int kv_dtype, const void* k_scale, const void* v_scale,
    int use_wmma, int splits, int bkv,
    const void* key_bias, int key_bias_stride);

// Legacy one-block-per-head fused decode (the ORIGINAL baseline that the
// OPTIMIZATION.md 10-20x figure was measured against). No window/sink/split-K.
extern "C" int hip_gqa_fused_decode(
    void* stream, const void* Q, const void* Kcache, const void* Vcache,
    void* O, int B, int H, int G, int d, int skv, int max_seq,
    float scale, const void* seqlens_k);

// Partials workspace capacity in splits. Must be >= the launcher's autotune
// ceiling (kFlashDecodeMaxSplits=64 in gqa_kernel.hip) so the autotuned path
// can pick any split count without overflowing dPart.
static constexpr int MAX_SPLITS = 64;
// Production-baseline split count (what the EP locked before this change).
static constexpr int BASELINE_SPLITS = 8;

#define HIP_CHECK(expr)                                                        \
  do {                                                                         \
    hipError_t _e = (expr);                                                    \
    if (_e != hipSuccess) {                                                    \
      fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(_e),        \
              __FILE__, __LINE__);                                             \
      std::exit(1);                                                            \
    }                                                                          \
  } while (0)

struct Case {
  const char* name;
  int B, H, G, D, max_seq, total;  // total = effective KV length (seqlens_k+1)
  int window;                       // <=0 = full attention
  int sink;                         // head_sink present
  int smooth;                       // use_smooth_softmax (no explicit sink)
  int pad;                          // > 0: key_bias marks batch b's first
                                    // b*pad keys as left padding
  // Bias of a padded key. The fp16 lower bound is what the ONNX mask uses;
  // -inf (and -3.4e38, which rounds to -inf in fp16) must not turn a fully
  // masked KV split into NaN.
  float pad_value = -65504.0f;
  int copy = 0, copy_splits = 0;
  // 1: one buffer is passed as both the K and the V cache, as absorbed latent
  // attention passes its latent cache.
  int shared_kv = 0;
  int stream_hb = 0, stream_splits = 0, stream_reject = 0;
  float custom_scale = 0;
  std::vector<int> sequence_override;
  bool capacity_explicit = false;

};

// results.csv shape: the parameters that tell any two cases apart. The window,
// sink, smooth, pad, COPY and shared-KV fields appear only when set.
static std::string case_shape(const Case& c) {
  std::string s = "B" + std::to_string(c.B) + "_H" + std::to_string(c.H) +
                  "_G" + std::to_string(c.G) + "_D" + std::to_string(c.D) +
                  "_len" + std::to_string(c.total);
  if (c.window > 0) s += "_win" + std::to_string(c.window);
  if (c.sink) s += "_sink";
  if (c.smooth) s += "_smooth";
  if (c.pad > 0) s += "_pad" + std::to_string(c.pad);
  if (c.pad > 0 && std::isinf(c.pad_value)) s += "_ninf";
  else if (c.pad > 0 && c.pad_value < -65504.0f) s += "_m3e38";
  if (c.copy) s += "_copy_splits" + std::to_string(c.copy_splits);
  if (c.shared_kv) s += "_sharedkv";
  if (c.stream_hb) s += "_streamHB" + std::to_string(c.stream_hb);
  if (c.stream_hb || c.capacity_explicit) s += "_cap" + std::to_string(c.max_seq);
  if (c.custom_scale) s += "_scale" + std::to_string(c.custom_scale);
  if (!c.sequence_override.empty()) {
    s += "_seq";
    for (size_t i = 0; i < c.sequence_override.size(); ++i) {
      if (i) s += "+";
      s += std::to_string(c.sequence_override[i]);
    }
  }
  return s;
}

// key_bias rows [B, max_seq]: 0 for a real key, pad_value for padding. Empty
// when the case has no padding.
static std::vector<float> make_key_bias(const Case& c) {
  if (c.pad <= 0) return {};
  std::vector<float> kb((size_t)c.B * c.max_seq, 0.0f);
  for (int b = 0; b < c.B; ++b)
    for (int kv = 0; kv < b * c.pad && kv < c.max_seq; ++kv)
      kb[(size_t)b * c.max_seq + kv] = c.pad_value;
  return kb;
}

// One collected result row for the Markdown perf report. The three latency
// columns are fixed-config vs autotune on the SAME kernel (see file header);
// under --prod-only the two fixed-config columns are left at zero:
//   ms_fix_scalar8 = [fix-scalar8] force scalar split kernel @ 8 splits
//   ms_fix_def8    = [fix-def8]    force default impl @ 8 splits
//   ms_v2          = [v2]          autotuned (impl, split-count)
struct Row {
  std::string name;
  int H, G, D, len, window, sink, smooth;
  double ms_fix_scalar8, ms_fix_def8, ms_v2;
  double l2_v2;
  bool ok;
};
static std::vector<Row> g_rows;
static bool g_do_fused = false;  // --fused: also time the oldest one-block/head decode
static bool g_md = false;        // --md: suppress per-case text, emit Markdown table
static bool g_prod_only = false; // --prod-only: time only the autotuned config
static std::string g_only;       // --only: run just the models matching this

// ---- CPU fp32 reference ---------------------------------------------------
static void cpu_reference(const Case& c,
                          const std::vector<float>& Q,    // [B,H,D]
                          const std::vector<float>& K,    // [B,G,max_seq,D]
                          const std::vector<float>& V,    // [B,G,max_seq,D]
                          const std::vector<int>& seqlens,// [B]
                          const std::vector<float>& sink, // [H] (natural units)
                          const std::vector<float>& kb,   // [B,max_seq] or empty
                          float scale,
                          std::vector<float>& O) {        // [B,H,D]
  const int B = c.B, H = c.H, G = c.G, D = c.D, max_seq = c.max_seq;
  const int hpg = H / G;
  auto bias = [&](int b, int kv) {
    return kb.empty() ? 0.0f : kb[(size_t)b * max_seq + kv];
  };
  O.assign((size_t)B * H * D, 0.0f);
  for (int b = 0; b < B; ++b) {
    int64_t raw = int64_t(seqlens[b]) + 1;
    int eff = raw < 0 ? 0 : (raw > max_seq ? max_seq : raw);
    int kv_lo = (c.window > 0 && eff > c.window) ? (eff - c.window) : 0;
    for (int h = 0; h < H; ++h) {
      int g = h / hpg;
      const float* q = &Q[((size_t)b * H + h) * D];
      // max
      float m = -INFINITY;
      for (int kv = kv_lo; kv < eff; ++kv) {
        const float* k = &K[(((size_t)b * G + g) * max_seq + kv) * D];
        float dot = 0.0f;
        for (int e = 0; e < D; ++e) dot += q[e] * k[e];
        float s = dot * scale + bias(b, kv);
        if (s > m) m = s;
      }
      if (!std::isfinite(m)) {
        // empty slice: with sink the answer is 0; without, also 0 here.
        continue;
      }
      float l = 0.0f;
      std::vector<float> acc(D, 0.0f);
      for (int kv = kv_lo; kv < eff; ++kv) {
        const float* k = &K[(((size_t)b * G + g) * max_seq + kv) * D];
        const float* v = &V[(((size_t)b * G + g) * max_seq + kv) * D];
        float dot = 0.0f;
        for (int e = 0; e < D; ++e) dot += q[e] * k[e];
        float p = std::exp(dot * scale + bias(b, kv) - m);
        l += p;
        for (int e = 0; e < D; ++e) acc[e] += p * v[e];
      }
      if (c.sink) {
        l += std::exp(sink[h] - m);
      } else if (c.smooth) {
        l += std::exp(0.0f - m);
      }
      float inv = 1.0f / (l < 1e-6f ? 1e-6f : l);
      float* o = &O[((size_t)b * H + h) * D];
      for (int e = 0; e < D; ++e) o[e] = acc[e] * inv;
    }
  }
}

static double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0.0, den = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    double d = (double)a[i] - (double)b[i];
    num += d * d;
    den += (double)b[i] * (double)b[i];
  }
  return std::sqrt(num / (den + 1e-12));
}
static float max_abs(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0.0f;
  for (size_t i = 0; i < a.size(); ++i)
    m = std::max(m, std::fabs(a[i] - b[i]));
  return m;
}

// Decode configurations the harness exercises.
//   AUTO       : production flow after this change -- launcher autotunes
//                (impl, split-count<=64) per shape and caches the winner.
//   BASELINE   : production flow BEFORE this change -- default impl
//                (wmma@d64 / scalar@d128) locked at K_SPLITS=8.
//   SCALAR8/WMMA8: force one impl at 8 splits (correctness A/B coverage).
enum DecodeMode { MODE_AUTO, MODE_BASELINE, MODE_SCALAR8, MODE_WMMA8 };

// Fixed configs go through hip_gqa_flash_decode_configured: when the kernels
// are a separate DLL, _putenv_s from this executable does not reach the
// getenv of the DLL's C runtime, so the HIPDNN_GQA_DECODE_* overrides would be
// ignored. The overrides are cleared so a statically linked build does not
// apply them on top of the explicit config; the kernel latches them on its
// first decode call, so clearing has to happen before that call.
static void clear_mode_env() {
  _putenv_s("HIPDNN_GQA_DECODE_SCALAR", "");
  _putenv_s("HIPDNN_GQA_DECODE_WMMA", "");
  _putenv_s("HIPDNN_GQA_DECODE_SPLITS", "");
}

// Mirrors flash_decode_wmma_supported in gqa_kernel.hip.
static bool decode_wmma_supported(const Case& c) {
  const int hpg = c.H / c.G;
  return (hpg == 4 && (c.D == 64 || c.D == 128)) || (hpg == 8 && c.D == 64);
}

// ---- run one launcher config; returns the adaptive UT median --------------------
static double run_kernel(DecodeMode mode, const Case& c, float scale,
                         const __half* dQ, const __half* dK, const __half* dV,
                         __half* dO, float* dPart, const int* dSeq,
                         const __half* dSink, const __half* dKb, int iters,
                         const hipdnn_ep_test::ColdKvCopies& kv,
                         std::vector<float>& host_O, std::string* actual_config=nullptr) {
  clear_mode_env();

  const int B = c.B, H = c.H, G = c.G, D = c.D, max_seq = c.max_seq;
  const void* sinkp = c.sink ? (const void*)dSink : nullptr;
  // -1 autotunes; otherwise the impl at BASELINE_SPLITS splits. A geometry
  // without a WMMA instance runs the scalar kernel under MODE_WMMA8.
  const bool wmma_ok = decode_wmma_supported(c);
  const int use_wmma = mode == MODE_SCALAR8  ? 0
                       : mode == MODE_WMMA8  ? (wmma_ok ? 1 : 0)
                       : mode == MODE_BASELINE ? (wmma_ok && D == 64 ? 1 : 0)
                                               : -1;
  hip_gqa_decode_config_v2 online_config{};bool used_online=false;
  auto launch = [&](const void* k, const void* v, int kv_rows) {
    if (use_wmma < 0 && std::isfinite(scale) && scale > 0 &&
        (D == 128 || D == 256) && !sinkp && !c.smooth && !dKb) {
      used_online=true;
      return hip_gqa_flash_decode_online_v2(nullptr,dQ,k,v,dO,dPart,B,H,G,D,
          c.total,kv_rows,MAX_SPLITS,scale,dSeq,c.window,&online_config,sizeof(online_config));
    }
    if (use_wmma < 0)
      return hip_gqa_flash_decode(nullptr, dQ, k, v, dO, dPart, B, H, G, D,
                                  c.total, kv_rows, MAX_SPLITS, scale, dSeq,
                                  c.window, sinkp, c.smooth, HIP_KV_DTYPE_FP16,
                                  nullptr, nullptr, dKb, max_seq);
    return hip_gqa_flash_decode_configured(
        nullptr, dQ, k, v, dO, dPart, B, H, G, D, c.total, kv_rows, MAX_SPLITS,
        scale, dSeq, c.window, sinkp, c.smooth, HIP_KV_DTYPE_FP16, nullptr,
        nullptr, use_wmma, BASELINE_SPLITS, /*bkv=*/16, dKb, max_seq);
  };

  // Warmup + correctness fetch. For AUTO this first call also runs the autotune
  // pass (timed candidates) and caches the winner; subsequent calls reuse it.
  HIP_CHECK((hipError_t)launch(dK, dV, max_seq));
  HIP_CHECK((hipError_t)launch(kv.k(kv.count() - 1), kv.v(kv.count() - 1), max_seq));
  HIP_CHECK(hipDeviceSynchronize());
  host_O.resize((size_t)B * H * D);
  {
    std::vector<__half> tmp((size_t)B * H * D);
    HIP_CHECK(hipMemcpy(tmp.data(), dO, tmp.size() * sizeof(__half),
                        hipMemcpyDeviceToHost));
    for (size_t i = 0; i < tmp.size(); ++i) host_O[i] = __half2float(tmp[i]);
  }

  if(used_online&&actual_config) {
    *actual_config="online:route="+std::to_string(online_config.route)+
        ";wmma="+std::to_string(online_config.use_wmma)+";splits="+std::to_string(online_config.splits)+
        ";bkv="+std::to_string(online_config.bkv)+";hb="+std::to_string(online_config.hb);
  }
  // Config capture belongs to the preceding correctness call.
  _putenv_s("HIPDNN_GQA_AUTOTUNE_LOG", "");
  return hipdnn_ep_test::rotatedMeanMs(nullptr, iters, kv, [&](int i) {
    return launch(kv.k(i), kv.v(i), kv.rows());
  }, used_online ? "hip_gqa_flash_decode_online_v2" :
     use_wmma < 0 ? "hip_gqa_flash_decode" : "hip_gqa_flash_decode_configured");
}

#ifdef HIPDNN_LUT_LINKED_EXTERNALLY
// MODE=lut path: resolve a config from the real embedded LUT (the same
// hip_gqa_autotune_resolve_decode() real/gqa.cpp calls in production), then
// dispatch it through the lookup-only entry point instead of autotuning.
static double run_kernel_lut(const Case& c, float scale,
                             const __half* dQ, const __half* dK, const __half* dV,
                             __half* dO, float* dPart, const int* dSeq,
                             const __half* dSink, const __half* dKb, int iters,
                             const hipdnn_ep_test::ColdKvCopies& kv,
                             std::vector<float>& host_O,
                             hipdnn_ep::GqaTuneSource& out_source,
                             hip_gqa_decode_config_v2& out_config) {
  const int B = c.B, H = c.H, G = c.G, D = c.D, max_seq = c.max_seq;
  const void* sinkp = c.sink ? (const void*)dSink : nullptr;
  const int eff_skv = (c.window > 0 && c.total > c.window) ? c.window : c.total;

  hipdnn_ep::GqaDecodeRequest req{};
  req.kv_dtype = HIP_KV_DTYPE_FP16;
  req.batch = B;
  req.num_heads = H;
  req.kv_num_heads = G;
  req.head_dim = D;
  req.effective_skv = eff_skv;
  req.max_splits = MAX_SPLITS;
  req.local_window = c.window;

  void* policy = hip_gqa_autotune_create(nullptr);
  hipdnn_ep::GqaDecodeResultV2 res{};
  const bool eligible = std::isfinite(scale) && scale > 0 &&
      (D == 128 || D == 256) && !sinkp && !c.smooth && !dKb &&
      ((reinterpret_cast<uintptr_t>(dQ) | reinterpret_cast<uintptr_t>(dK) |
        reinterpret_cast<uintptr_t>(dV) | reinterpret_cast<uintptr_t>(dPart)) % 16 == 0);
  if (eligible) hip_gqa_autotune_resolve_decode_v2(policy, &req, &res);
  else {
    hipdnn_ep::GqaDecodeResult old{};
    hip_gqa_autotune_resolve_decode(policy, &req, &old);
    res = {{HIP_GQA_DECODE_LEGACY, old.config.use_wmma ? 1 : 0,
            old.config.splits, old.config.bkv, 0}, old.source, old.distance};
  }
  hip_gqa_autotune_destroy(policy);
  out_source = res.source;
  out_config = res.config;

  auto launch = [&](const void *k, const void *v, int rows) {
    if (eligible && res.source == hipdnn_ep::GqaTuneSource::Heuristic)
      return hip_gqa_flash_decode_online_v2(nullptr, dQ, k, v, dO, dPart,
          B, H, G, D, c.total, rows, MAX_SPLITS, scale, dSeq, c.window,
          &res.config, sizeof(res.config));
    return hip_gqa_flash_decode_configured_v2(nullptr, dQ, k, v, dO, dPart,
        B, H, G, D, c.total, rows, MAX_SPLITS, scale, dSeq, c.window, sinkp,
        c.smooth, HIP_KV_DTYPE_FP16, nullptr, nullptr, dKb, max_seq,
        &res.config, sizeof(res.config));
  };
  HIP_CHECK((hipError_t)launch(dK, dV, max_seq));
  HIP_CHECK((hipError_t)launch(kv.k(kv.count() - 1), kv.v(kv.count() - 1), max_seq));
  out_config = res.config;
  HIP_CHECK(hipDeviceSynchronize());
  host_O.resize((size_t)B * H * D);
  {
    std::vector<__half> tmp((size_t)B * H * D);
    HIP_CHECK(hipMemcpy(tmp.data(), dO, tmp.size() * sizeof(__half),
                        hipMemcpyDeviceToHost));
    for (size_t i = 0; i < tmp.size(); ++i) host_O[i] = __half2float(tmp[i]);
  }

  // Config capture belongs to the preceding correctness call.
  _putenv_s("HIPDNN_GQA_AUTOTUNE_LOG", "");
  return hipdnn_ep_test::rotatedMeanMs(nullptr, iters, kv, [&](int i) {
    return launch(kv.k(i), kv.v(i), kv.rows());
  }, eligible && res.source == hipdnn_ep::GqaTuneSource::Heuristic ?
     "hip_gqa_flash_decode_online_v2" : "hip_gqa_flash_decode_configured_v2");
}
#endif  // HIPDNN_LUT_LINKED_EXTERNALLY

// Legacy fused decode (original baseline). Only valid without window/sink.
static double run_fused(const Case& c, float scale,
                        const __half* dQ, const __half* dK, const __half* dV,
                        __half* dO, const int* dSeq, int iters,
                        const hipdnn_ep_test::ColdKvCopies& kv,
                        std::vector<float>& host_O) {
  const int B = c.B, H = c.H, G = c.G, D = c.D, max_seq = c.max_seq;
  HIP_CHECK((hipError_t)hip_gqa_fused_decode(
      nullptr, dQ, dK, dV, dO, B, H, G, D, c.total, max_seq, scale, dSeq));
  HIP_CHECK(hipDeviceSynchronize());
  host_O.resize((size_t)B * H * D);
  {
    std::vector<__half> tmp((size_t)B * H * D);
    HIP_CHECK(hipMemcpy(tmp.data(), dO, tmp.size() * sizeof(__half),
                        hipMemcpyDeviceToHost));
    for (size_t i = 0; i < tmp.size(); ++i) host_O[i] = __half2float(tmp[i]);
  }
  // Config capture belongs to the preceding correctness call.
  _putenv_s("HIPDNN_GQA_AUTOTUNE_LOG", "");
  return hipdnn_ep_test::rotatedMeanMs(nullptr, iters, kv, [&](int i) {
    return hip_gqa_fused_decode(nullptr, dQ, kv.k(i), kv.v(i), dO, B, H, G, D,
                         c.total, kv.rows(), scale, dSeq);
  }, "hip_gqa_fused_decode");
}

extern "C" int hip_gqa_flash_decode_fused_copy(
    void*, const void*, const void*, const void*, const void*, const void*,
    void*, void*, void*, void*, int, int, int, int, int, int, int, int, int,
    float, const void*, int, const void*, int);

static int run_case(const Case& c, int iters, unsigned seed, bool verbose, const hipdnn_ep_test::timing::RankRow* rank_row = nullptr) {
  if (c.copy) {
    if (const char* error = gqaCopyInputError(c.B, c.H, c.G, c.D,
        c.max_seq, c.total, c.window, c.copy_splits, MAX_SPLITS)) {
      std::fprintf(stderr, "Invalid COPY input: %s\n", error);
      return 1;
    }
  }
  hipdnn_ep_test::timing::CaseScope timing_case("gqa/decode/Xfp16_Wfp16_Yfp16", case_shape(c), "hip_gqa_flash_decode");
  const UtGqaShape rank_shape{c.B, c.H, c.G, c.D, 1, c.total, c.window, 0, MAX_SPLITS};
  if (rank_row && std::getenv("HIPDNN_UT_RANK_CATALOG")) {
#ifdef HIPDNN_UT_RANK_GQA_ADAPTER
    hipdnn_ep_test::timing::printGqaCatalog(rank_shape);
    return 0;
#else
    throw std::runtime_error("UT rank: GQA catalog requires standalone RANK=1 build");
#endif
  }
  const int B = c.B, H = c.H, G = c.G, D = c.D, max_seq = c.max_seq;
  if (H % G != 0) { printf("[skip] %s: H%%G!=0\n", c.name); return 0; }
  const float scale = c.custom_scale ? c.custom_scale : 1.0f / std::sqrt((float)D);

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::vector<float> Q((size_t)B * H * D);
  std::vector<float> K((size_t)B * G * max_seq * D);
  std::vector<float> Vv((size_t)B * G * max_seq * D);
  std::vector<float> Sink(H);
  std::vector<int> Seq(B, c.total - 1);
  if (!c.sequence_override.empty()) {
    if (c.sequence_override.size() != size_t(B)) throw std::invalid_argument("seq-lens must have B inclusive indices");
    Seq = c.sequence_override;
  }
  for (auto& x : Q) x = dist(rng);
  for (auto& x : K) x = dist(rng);
  for (auto& x : Vv) x = dist(rng);
  for (auto& x : Sink) x = dist(rng);  // natural-unit sink logits
  if (c.shared_kv) Vv = K;

  const std::vector<float> Kb = make_key_bias(c);
  std::vector<float> ref;
  cpu_reference(c, Q, K, Vv, Seq, Sink, Kb, scale, ref);

  // fp16 device copies.
  auto to_half = [](const std::vector<float>& f) {
    std::vector<__half> h(f.size());
    for (size_t i = 0; i < f.size(); ++i) h[i] = __float2half(f[i]);
    return h;
  };
  auto hQ = to_half(Q), hK = to_half(K), hV = to_half(Vv), hSink = to_half(Sink);
  gqaInputBinding(case_shape(c).c_str(), "Q_fp16", hQ);
  gqaInputBinding(case_shape(c).c_str(), "K_fp16", hK);
  gqaInputBinding(case_shape(c).c_str(), "V_fp16", hV);
  gqaInputBinding(case_shape(c).c_str(), "sink_fp16", hSink);
  gqaInputBinding(case_shape(c).c_str(), "seq_i32", Seq);
  gqaInputBinding(case_shape(c).c_str(), "key_bias_fp32", Kb);

  __half *dQ, *dK, *dV, *dO, *dSink, *dOBase;
  float* dPart;
  float* dPartBase;
  int* dSeq;
  hipdnn_ep_test::GpuExecutionScope gpu_execution([] { HIP_CHECK(hipDeviceSynchronize()); });
  HIP_CHECK(hipMalloc(&dQ, hQ.size() * sizeof(__half)));
  HIP_CHECK(hipMalloc(&dK, hK.size() * sizeof(__half)));
  if (c.shared_kv) dV = dK;
  else HIP_CHECK(hipMalloc(&dV, hV.size() * sizeof(__half)));
  const size_t output_count=size_t(B)*H*D, partial_count=size_t(B)*H*MAX_SPLITS*(D+2);
  const size_t output_guard=c.stream_hb?16:0, partial_guard=c.stream_hb?64:0;
  HIP_CHECK(hipMalloc(&dOBase, (output_count+2*output_guard)*sizeof(__half)));dO=dOBase+output_guard;
  if(output_guard){std::vector<__half> init(output_count+2*output_guard,__float2half(19));HIP_CHECK(hipMemcpy(dOBase,init.data(),init.size()*2,hipMemcpyHostToDevice));}
  HIP_CHECK(hipMalloc(&dSink, hSink.size() * sizeof(__half)));
  HIP_CHECK(hipMalloc(&dSeq, (size_t)B * sizeof(int)));
  HIP_CHECK(hipMalloc(&dPartBase,(partial_count+2*partial_guard)*sizeof(float)));dPart=dPartBase+partial_guard;
  if(partial_guard){std::vector<float> init(partial_count+2*partial_guard,19);HIP_CHECK(hipMemcpy(dPartBase,init.data(),init.size()*4,hipMemcpyHostToDevice));}
  HIP_CHECK(hipMemcpy(dQ, hQ.data(), hQ.size() * sizeof(__half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dK, hK.data(), hK.size() * sizeof(__half), hipMemcpyHostToDevice));
  if (dV != dK)
    HIP_CHECK(hipMemcpy(dV, hV.data(), hV.size() * sizeof(__half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dSink, hSink.data(), hSink.size() * sizeof(__half), hipMemcpyHostToDevice));
  HIP_CHECK(hipMemcpy(dSeq, Seq.data(), Seq.size() * sizeof(int), hipMemcpyHostToDevice));
  __half* dKb = nullptr;
  if (!Kb.empty()) {
    const auto hKb = to_half(Kb);
    HIP_CHECK(hipMalloc(&dKb, hKb.size() * sizeof(__half)));
    HIP_CHECK(hipMemcpy(dKb, hKb.data(), hKb.size() * sizeof(__half),
                        hipMemcpyHostToDevice));
  }


  // Cover every request's visible rows. A short request can read row zero
  // even when the longest request's sliding window starts near the cache end.
  int kv_lo = max_seq, kv_hi = 0;
  for (int last : Seq) {
    const int length = int(std::max<int64_t>(0, std::min<int64_t>(max_seq, int64_t(last) + 1)));
    if (!length) continue;
    kv_hi = std::max(kv_hi, length);
    kv_lo = std::min(kv_lo, c.window > 0 ? std::max(0, length - c.window) : 0);
  }
  if (!kv_hi) kv_lo = 0;
  std::printf("GQA_KV_VISIBLE lo=%d hi=%d capacity=%d batch=%d\n", kv_lo, kv_hi, max_seq, B);
  auto kv_owner = std::make_unique<hipdnn_ep_test::ColdKvCopies>(
      dK, dV, B * G, max_seq, static_cast<size_t>(D) * sizeof(__half), kv_lo, kv_hi);
  const auto& kv = *kv_owner;
  if (kv.rows() != max_seq) throw std::runtime_error("KV rotation changed cache capacity");
  auto finish_device = [&] {
    kv_owner.reset();
    hipFree(dQ); hipFree(dK); if (dV != dK) hipFree(dV); hipFree(dOBase);
    hipFree(dSink); hipFree(dSeq); hipFree(dPartBase);
    if (dKb) hipFree(dKb);
    gpu_execution.finish();
  };


  if (c.copy) {
    // Test the public COPY=true entry: history reads, KV append and attention.
    // The existing cold-KV rotation and complete-call timer remain the owner.
    constexpr size_t guard = 16;
    const __half sentinel = __float2half(19.0f);
    std::vector<__half> nk(static_cast<size_t>(G) * D), nv(nk.size());
    for (int g = 0; g < G; ++g)
      for (int e = 0; e < D; ++e) {
        nk[g * D + e] = hK[(static_cast<size_t>(g) * max_seq + c.total - 1) * D + e];
        nv[g * D + e] = hV[(static_cast<size_t>(g) * max_seq + c.total - 1) * D + e];
      }
    __half *dnk, *dnv, *nkbase, *nvbase, *pastkbase, *pastvbase, *pk, *pv, *co;
    std::vector<__half> expected_k(hK.size() + 2 * guard, sentinel);
    std::vector<__half> expected_v(hV.size() + 2 * guard, sentinel);
    std::vector<__half> expected_o(ref.size() + 2 * guard, sentinel);
    for (int g = 0; g < G; ++g)
      for (int row = 0; row < c.total; ++row)
        for (int e = 0; e < D; ++e) {
          const size_t at = (static_cast<size_t>(g) * max_seq + row) * D + e;
          expected_k[guard + at] = hK[at]; expected_v[guard + at] = hV[at];
        }
    std::vector<__half> guarded_nk(nk.size() + 2 * guard, sentinel), guarded_nv(nv.size() + 2 * guard, sentinel);
    std::copy(nk.begin(), nk.end(), guarded_nk.begin() + guard);
    std::copy(nv.begin(), nv.end(), guarded_nv.begin() + guard);
    std::vector<__half> guarded_pastk(hK.size() + 2 * guard, sentinel), guarded_pastv(hV.size() + 2 * guard, sentinel);
    std::copy(hK.begin(), hK.end(), guarded_pastk.begin() + guard);
    std::copy(hV.begin(), hV.end(), guarded_pastv.begin() + guard);
    HIP_CHECK(hipMalloc(&nkbase, guarded_nk.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&nvbase, guarded_nv.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&pastkbase, guarded_pastk.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&pastvbase, guarded_pastv.size() * sizeof(__half)));
    dnk = nkbase + guard; dnv = nvbase + guard;
    HIP_CHECK(hipMemcpy(nkbase, guarded_nk.data(), guarded_nk.size() * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(nvbase, guarded_nv.data(), guarded_nv.size() * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(pastkbase, guarded_pastk.data(), guarded_pastk.size() * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(pastvbase, guarded_pastv.data(), guarded_pastv.size() * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMalloc(&pk, expected_k.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&pv, expected_v.size() * sizeof(__half)));
    HIP_CHECK(hipMalloc(&co, expected_o.size() * sizeof(__half)));
    HIP_CHECK(hipMemcpy(dnk, nk.data(), nk.size() * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(dnv, nv.data(), nv.size() * sizeof(__half), hipMemcpyHostToDevice));
    std::vector<__half> blank(expected_k.size(), sentinel);
    HIP_CHECK(hipMemcpy(pk, blank.data(), blank.size() * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(pv, blank.data(), blank.size() * sizeof(__half), hipMemcpyHostToDevice));
    HIP_CHECK(hipMemcpy(co, expected_o.data(), expected_o.size() * sizeof(__half), hipMemcpyHostToDevice));
    auto launch_copy = [&](const void* k, const void* v, int rows) {
      return hip_gqa_flash_decode_fused_copy(nullptr, dQ, k, v, dnk, dnv,
          pk + guard, pv + guard, co + guard, dPart, B, H, G, D, c.total - 1,
          rows, max_seq, MAX_SPLITS, c.copy_splits, scale,
          c.sink ? dSink : nullptr, c.smooth, dKb, max_seq);
    };
    int rc = launch_copy(pastkbase + guard, pastvbase + guard, max_seq);
    if (rc) {
      HIP_CHECK(hipDeviceSynchronize());
      hipFree(nkbase); hipFree(nvbase); hipFree(pastkbase); hipFree(pastvbase); hipFree(pk); hipFree(pv); hipFree(co);
      finish_device();
      std::printf("COPY_DECLINED B=%d H=%d G=%d D=%d past=%d capacity=%d splits=%d rc=%d\n",
                  B, H, G, D, c.total - 1, max_seq, c.copy_splits, rc);
      return 1;
    }
    HIP_CHECK(hipDeviceSynchronize());
    const double ms = hipdnn_ep_test::rotatedMeanMs(nullptr, 0, kv, [&](int i) {
      return launch_copy(kv.k(i), kv.v(i), kv.rows());
    }, "hip_gqa_flash_decode_fused_copy");
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<__half> actual_k(expected_k.size()), actual_v(expected_v.size()), actual_o(expected_o.size());
    std::vector<__half> source_k(hK.size()), source_v(hV.size()), new_k(guarded_nk.size()), new_v(guarded_nv.size());
    std::vector<__half> actual_pastk(guarded_pastk.size()), actual_pastv(guarded_pastv.size());
    HIP_CHECK(hipMemcpy(actual_k.data(), pk, actual_k.size() * sizeof(__half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(actual_v.data(), pv, actual_v.size() * sizeof(__half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(actual_o.data(), co, actual_o.size() * sizeof(__half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(source_k.data(), dK, source_k.size() * sizeof(__half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(source_v.data(), dV, source_v.size() * sizeof(__half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(new_k.data(), nkbase, new_k.size() * sizeof(__half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(new_v.data(), nvbase, new_v.size() * sizeof(__half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(actual_pastk.data(), pastkbase, actual_pastk.size() * sizeof(__half), hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(actual_pastv.data(), pastvbase, actual_pastv.size() * sizeof(__half), hipMemcpyDeviceToHost));
    hipFree(nkbase); hipFree(nvbase); hipFree(pastkbase); hipFree(pastvbase); hipFree(pk); hipFree(pv); hipFree(co);
    finish_device();
    bool guards_ok = !std::memcmp(actual_k.data(), expected_k.data(), actual_k.size() * sizeof(__half)) &&
                     !std::memcmp(actual_v.data(), expected_v.data(), actual_v.size() * sizeof(__half));
    guards_ok = guards_ok && !std::memcmp(source_k.data(), hK.data(), hK.size() * sizeof(__half)) &&
                !std::memcmp(source_v.data(), hV.data(), hV.size() * sizeof(__half)) &&
                !std::memcmp(new_k.data(), guarded_nk.data(), guarded_nk.size() * sizeof(__half)) &&
                !std::memcmp(new_v.data(), guarded_nv.data(), guarded_nv.size() * sizeof(__half));
    guards_ok = guards_ok && !std::memcmp(actual_pastk.data(), guarded_pastk.data(), guarded_pastk.size() * sizeof(__half)) &&
                !std::memcmp(actual_pastv.data(), guarded_pastv.data(), guarded_pastv.size() * sizeof(__half));
    std::vector<float> output(ref.size());
    for (size_t i = 0; i < actual_o.size(); ++i) {
      if (i < guard || i >= guard + ref.size())
        guards_ok = guards_ok && __half2float(actual_o[i]) == 19.0f;
      else output[i - guard] = __half2float(actual_o[i]);
    }
    const double error = rel_l2(output, ref);
    const bool ok = guards_ok && error < 2e-2;
    hipdnn_ep_test::CsvWriter csv;
    hipdnn_ep_test::CsvRow row;
    row.shape = case_shape(c); row.config = "copy:splits=" + std::to_string(c.copy_splits);
    row.time_ms = ms; row.rel_l2 = error; row.verdict = ok ? "PASS" : "FAIL"; csv.write(row);
    std::printf("COPY_VALIDATION %s source/new/present/output_guards=%s relL2=%.8g ms=%.8g %s\n",
                row.shape.c_str(), guards_ok ? "PASS" : "FAIL", error, ms, row.verdict.c_str());
    return ok ? 0 : 1;
  }

  if (c.stream_hb) {
    if (rank_row || c.copy) throw std::invalid_argument("stream pin conflicts with rank or copy");
    const hip_gqa_decode_config_v2 config{HIP_GQA_DECODE_STREAM, 0, c.stream_splits, 0, c.stream_hb};
    auto launch = [&](const void* k, const void* v, int rows) {
      return hip_gqa_flash_decode_configured_v2(nullptr,dQ,k,v,dO,dPart,B,H,G,D,c.total,rows,
          MAX_SPLITS,scale,dSeq,c.window,c.sink?dSink:nullptr,c.smooth,HIP_KV_DTYPE_FP16,
          nullptr,nullptr,dKb,max_seq,&config,sizeof(config));
    };
    const int rc = launch(dK,dV,max_seq);
    if (c.stream_reject) {
      HIP_CHECK(hipDeviceSynchronize()); finish_device();
      std::printf("STREAM_REJECTION %s rc=%d %s\n",case_shape(c).c_str(),rc,rc ? "PASS" : "FAIL");
      return rc ? 0 : 1;
    }
    if (rc) throw std::runtime_error("explicit streaming config rejected; no fallback");
    HIP_CHECK(hipDeviceSynchronize());
    std::vector<__half> raw(size_t(B)*H*D), actualQ(hQ.size()), actualK(hK.size()), actualV(hV.size());
    std::vector<int> actualSeq(Seq.size());
    HIP_CHECK(hipMemcpy(raw.data(),dO,raw.size()*2,hipMemcpyDeviceToHost));
    std::vector<float> output(raw.size());for(size_t i=0;i<raw.size();++i)output[i]=__half2float(raw[i]);
    const double original_error=rel_l2(output,ref);
    if (launch(kv.k(kv.count()-1),kv.v(kv.count()-1),max_seq))
      throw std::runtime_error("rotated streaming config rejected");
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(raw.data(),dO,raw.size()*sizeof(__half),hipMemcpyDeviceToHost));
    for(size_t i=0;i<raw.size();++i)output[i]=__half2float(raw[i]);
    const double rotated_error=rel_l2(output,ref);
    const double error=std::max(original_error,rotated_error);
    std::printf("STREAM_INPUT_VALIDATION original_relL2=%.8g rotated_relL2=%.8g\n",original_error,rotated_error);
    const double ms=hipdnn_ep_test::rotatedMeanMs(nullptr,0,kv,[&](int i){return launch(kv.k(i),kv.v(i),kv.rows());},"hip_gqa_flash_decode_configured_v2");
    HIP_CHECK(hipDeviceSynchronize());
    HIP_CHECK(hipMemcpy(actualQ.data(),dQ,actualQ.size()*2,hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(actualK.data(),dK,actualK.size()*2,hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(actualV.data(),dV,actualV.size()*2,hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(actualSeq.data(),dSeq,actualSeq.size()*4,hipMemcpyDeviceToHost));
    const bool readonly_ok=!std::memcmp(actualQ.data(),hQ.data(),hQ.size()*2)&&!std::memcmp(actualK.data(),hK.data(),hK.size()*2)&&!std::memcmp(actualV.data(),hV.data(),hV.size()*2)&&actualSeq==Seq;
    std::vector<__half> output_storage(output_count+2*output_guard);
    std::vector<float> partial_storage(partial_count+2*partial_guard);
    HIP_CHECK(hipMemcpy(output_storage.data(),dOBase,output_storage.size()*2,hipMemcpyDeviceToHost));
    HIP_CHECK(hipMemcpy(partial_storage.data(),dPartBase,partial_storage.size()*4,hipMemcpyDeviceToHost));
    bool guards_ok=true;
    for(size_t i=0;i<output_guard;++i)guards_ok=guards_ok&&__half2float(output_storage[i])==19&&__half2float(output_storage[output_guard+output_count+i])==19;
    for(size_t i=0;i<partial_guard;++i)guards_ok=guards_ok&&partial_storage[i]==19&&partial_storage[partial_guard+partial_count+i]==19;
    finish_device();
    const bool ok=readonly_ok&&guards_ok&&std::isfinite(error)&&error<2e-2;
    hipdnn_ep_test::CsvWriter csv;hipdnn_ep_test::CsvRow row;row.shape=case_shape(c);
    row.config="route=stream;hb="+std::to_string(c.stream_hb)+";splits="+std::to_string(c.stream_splits);
    row.time_ms=ms;row.rel_l2=error;row.verdict=ok?"PASS":"FAIL";csv.write(row);
    std::printf("STREAM_VALIDATION %s readonly=%s guards=%s relL2=%.8g ms=%.8g %s\n",row.shape.c_str(),readonly_ok?"PASS":"FAIL",guards_ok?"PASS":"FAIL",error,ms,row.verdict.c_str());
    return ok?0:1;
  }

  if (rank_row) {
#ifndef HIPDNN_UT_RANK_GQA_ADAPTER
    throw std::runtime_error("UT rank: GQA requires standalone RANK=1 build");
#else
    UtGqaConfig selected;
    auto choose = [&](const UtGqaConfig& config) { selected = config; };
    auto rank_launch = [&](const void* k, const void* v, int rows) -> int {
      if (selected.route == HIP_GQA_DECODE_STREAM) {
        const hip_gqa_decode_config_v2 config{HIP_GQA_DECODE_STREAM, selected.wmma,
            selected.splits, selected.bkv, selected.hb};
        return hip_gqa_flash_decode_configured_v2(nullptr, dQ, k, v, dO, dPart,
            B,H,G,D,c.total,rows,MAX_SPLITS,scale,dSeq,c.window,
            c.sink ? dSink : nullptr,c.smooth,HIP_KV_DTYPE_FP16,nullptr,nullptr,
            dKb,max_seq,&config,sizeof(config));
      }
      return hip_gqa_flash_decode_configured(nullptr, dQ, k, v, dO, dPart,
        B, H, G, D, c.total, rows, MAX_SPLITS, scale, dSeq, c.window,
        c.sink ? dSink : nullptr, c.smooth, HIP_KV_DTYPE_FP16, nullptr, nullptr,
        selected.wmma, selected.splits, selected.bkv, dKb, max_seq);
    };
    auto validate = [&]() {
      double error = 0.0;
      // Validate the original layout and the last rotated bank before timing.
      for (int copy : {-1, kv.count() - 1}) {
        const void* key = copy < 0 ? dK : kv.k(copy);
        const void* value = copy < 0 ? dV : kv.v(copy);
        if (rank_launch(key, value, max_seq))
          throw std::runtime_error("UT rank: GQA candidate launch failed");
        HIP_CHECK(hipDeviceSynchronize());
        std::vector<__half> raw(static_cast<size_t>(B) * H * D);
        HIP_CHECK(hipMemcpy(raw.data(), dO, raw.size() * sizeof(__half), hipMemcpyDeviceToHost));
        std::vector<float> output(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) output[i] = __half2float(raw[i]);
        const double current = rel_l2(output, ref);
        if (!(current < 2e-2))
          throw std::runtime_error("UT rank: GQA candidate CPU reference FAIL");
        error = std::max(error, current);
      }
      return error;
    };
    const auto options = hipdnn_ep_test::timing::gqaRankOptions(rank_shape, *rank_row, choose, validate);
    hipdnn_ep_test::rotatedMeanMs(nullptr, 0, kv, [&](int i) {
      return rank_launch(kv.k(i), kv.v(i), kv.rows());
    }, "hip_gqa_flash_decode_configured", &options);
    finish_device();
    return 0;
#endif
  }

  // ours = autotuned (impl + dynamic split-K); ori = production baseline
  // (default impl @ 8 splits). scalar8/wmma8 give per-impl correctness coverage.
  // --prod-only drops all three: when comparing two builds, the extra configs
  // would run between the timed ones and move the clock state under them.
  std::vector<float> O_auto, O_base, O_wmma, O_scalar, O_fused;

  // Capture the config from the first correctness call. run_kernel clears
  // the capture flag before entering the shared timer.
  std::string launched_cfg;
  auto timed = [&](DecodeMode mode, std::vector<float>& out, std::string* cfg) {
    double ms = 0.0;
    if (mode == MODE_AUTO && std::isfinite(scale) && scale > 0 &&
        (c.D == 128 || c.D == 256) && !c.sink && !c.smooth && !dKb)
      return run_kernel(mode, c, scale, dQ, dK, dV, dO, dPart, dSeq, dSink,
                        dKb, iters, kv, out, cfg);
    const std::vector<std::string> lines = hipdnn_ep_test::captureLogLines(
        "HIPDNN_GQA_AUTOTUNE_LOG", "_cfg_capture.tmp", [&]() {
          ms = run_kernel(mode, c, scale, dQ, dK, dV, dO, dPart, dSeq, dSink,
                          dKb, iters, kv, out, cfg);
        });
    if (cfg && cfg->empty())
      for (const std::string& line : lines) {
        const size_t knobs = line.find("-> ");
        if (line.find("[gqa-cfg]") != std::string::npos &&
            knobs != std::string::npos)
          *cfg = line.substr(knobs + 3);
      }
    return ms;
  };

  const hipdnn_ep_test::timing::ResultCapture auto_capture;
  double ms_auto = timed(MODE_AUTO, O_auto, &launched_cfg);
  const uint64_t auto_record_id = auto_capture.recordId(ms_auto);
  double ms_base = 0.0, ms_wmma = 0.0, ms_scalar = 0.0;
  double l2_base = 0.0, l2_wmma = 0.0, l2_scalar = 0.0, l2_ab = 0.0;
  if (!g_prod_only) {
    ms_base   = timed(MODE_BASELINE, O_base,   nullptr);
    ms_wmma   = timed(MODE_WMMA8,    O_wmma,   nullptr);
    ms_scalar = timed(MODE_SCALAR8,  O_scalar, nullptr);
  }


  // One-block-per-head fused decode = the OLDEST baseline (pre-split-K); only
  // valid without window/sink, and very slow at long context, so it is opt-in
  // (--fused); its calls follow the same adaptive UT policy.
  const bool fused_ok_shape =
      g_do_fused && (c.window <= 0 && !c.sink && !c.smooth && c.pad <= 0);
  double ms_fused = 0.0; double l2_fused = 0.0; bool fused_ran = false;
  if (fused_ok_shape) {
    int fiters = iters < 16 ? iters : 16;
    ms_fused = run_fused(c, scale, dQ, dK, dV, dO, dSeq, fiters, kv, O_fused);
    fused_ran = true;
  }

#ifdef HIPDNN_LUT_LINKED_EXTERNALLY
  const bool use_lut = kernel_ut_lookup_mode() && hip_gqa_autotune_table_loaded();
#else
  const bool use_lut = false;
#endif
  // Finish the device phase before CPU comparison and CSV emission. A later
  // lookup measurement reacquires admission while retaining owned input buffers.
  if (use_lut) gpu_execution.finish();
  else finish_device();
  if (!g_prod_only) {
    l2_base   = rel_l2(O_base, ref);
    l2_wmma   = rel_l2(O_wmma, ref);
    l2_scalar = rel_l2(O_scalar, ref);
    l2_ab     = rel_l2(O_wmma, O_scalar);
  }
  double l2_auto = rel_l2(O_auto, ref);
  if (fused_ran) l2_fused = rel_l2(O_fused, ref);

  const double tol = 2e-2;  // fp16 accumulation tolerance
  bool ok = (l2_auto < tol) && (!fused_ran || l2_fused < tol);
  if (!g_prod_only)
    ok = ok && (l2_base < tol) && (l2_wmma < tol) && (l2_scalar < tol);

  const std::string csv_shape = case_shape(c);
#ifdef HIPDNN_LUT_LINKED_EXTERNALLY
  if (use_lut) {
    hipdnn_ep_test::GpuExecutionScope gpu_lut([] { HIP_CHECK(hipDeviceSynchronize()); });
    using namespace hipdnn_ep_test;
    std::vector<float> O_lut;
    double ms_lut = 0.0;
    hipdnn_ep::GqaTuneSource src{};
    hip_gqa_decode_config_v2 lut_cfg{};
    // The resolver hands back the config and where it came from, so both are
    // read from it directly. Configuration logging stays disabled while
    // the lookup entry is timed.
    const timing::ResultCapture lut_capture;
    captureLogLines(nullptr, "", [&]() {
      ms_lut = run_kernel_lut(c, scale, dQ, dK, dV, dO, dPart, dSeq, dSink,
                              dKb, iters, kv, O_lut, src, lut_cfg);
    });
    const uint64_t lut_record_id = lut_capture.recordId(ms_lut);
    char lut_config[128];
    std::snprintf(lut_config, sizeof(lut_config),
                  "lookup:route=%d impl=%s splits=%d bkv=%d hb=%d (%s)",
                  lut_cfg.route, lut_cfg.use_wmma ? "wmma" : "scalar", lut_cfg.splits,
                  lut_cfg.bkv, lut_cfg.hb, hipdnn_ep::gqa_tune_source_name(src));
    finish_device();
    gpu_lut.finish();
    const double l2_lut = rel_l2(O_lut, ref);
    const bool lut_ok = l2_lut < tol;
    ok = ok && lut_ok;
    printf("   [lut] %s relL2=%.2e  %.4f ms  %s\n", lut_config, l2_lut, ms_lut,
           lut_ok ? "PASS" : "*** FAIL ***");

    CsvWriter csv;
    CsvRow row;
    row.shape = csv_shape;
    row.config = lut_config;
    row.time_ms = ms_lut;
    row.timing_record_id = lut_record_id;
    row.rel_l2 = l2_lut;
    row.verdict = lut_ok ? "PASS" : "FAIL";
    csv.write(row);
  } else {
    using namespace hipdnn_ep_test;
    CsvWriter csv;
    CsvRow row;
    row.shape = csv_shape;
    row.config = launched_cfg.empty() ? "unlogged" : "autotune:" + launched_cfg;
    row.time_ms = ms_auto;
    row.timing_record_id = auto_record_id;
    row.rel_l2 = l2_auto;
    row.verdict = ok ? "PASS" : "FAIL";
    csv.write(row);
  }
#else
  {
    using namespace hipdnn_ep_test;
    CsvWriter csv;
    CsvRow row;
    row.shape = csv_shape;
    row.config = launched_cfg.empty() ? "unlogged" : "autotune:" + launched_cfg;
    row.time_ms = ms_auto;
    row.timing_record_id = auto_record_id;
    row.rel_l2 = l2_auto;
    row.verdict = ok ? "PASS" : "FAIL";
    csv.write(row);
  }
#endif

  // Three columns: fixed-config vs autotune on the SAME kernel, so they measure
  // the value of per-shape tuning, not the difference between two versions:
  //   [fix-scalar8] = force scalar @ 8 splits  (ms_scalar / MODE_SCALAR8)
  //   [fix-def8]    = force default @ 8 splits (ms_base   / MODE_BASELINE)
  //   [v2]          = autotuned impl + splits  (ms_auto    / MODE_AUTO)
  if (g_md) {
    // nothing per case; emit_markdown prints the collected rows at the end
  } else if (g_prod_only) {
    printf("%-24s H%d G%d(hpg%d) D%d | len=%5d win=%3d sink=%d smooth=%d | "
           "relL2=%.2e  %.4f ms  %s\n",
           c.name, H, G, H / G, D, c.total, c.window, c.sink, c.smooth,
           l2_auto, ms_auto, ok ? "PASS" : "*** FAIL ***");
  } else {
    printf("%-24s H%d G%d(hpg%d) D%d | len=%d win=%d sink=%d smooth=%d\n",
           c.name, H, G, H / G, D, c.total, c.window, c.sink, c.smooth);
    printf("   relL2(v2 vs cpu)=%.2e  A/B(wmma vs scalar)=%.2e\n", l2_auto, l2_ab);
    printf("   latency  [fix-scalar8]=%.4f  [fix-def8]=%.4f  [v2]auto=%.4f ms\n",
           ms_scalar, ms_base, ms_auto);
    if (fused_ran) {
      printf("   speedup  v2-vs-scalar8=%.2fx  v2-vs-def8=%.2fx  (v2-vs-one-block/head=%.1fx)   %s\n",
             ms_scalar / ms_auto, ms_base / ms_auto, ms_fused / ms_auto,
             ok ? "PASS" : "*** FAIL ***");
    } else {
      printf("   speedup  v2-vs-scalar8=%.2fx  v2-vs-def8=%.2fx   %s\n",
             ms_scalar / ms_auto, ms_base / ms_auto, ok ? "PASS" : "*** FAIL ***");
    }
  }
  (void)l2_base; (void)l2_wmma; (void)l2_fused;
  if (verbose && !ok) {
    for (int i = 0; i < std::min(8, B * H * D); ++i)
      printf("      [%d] ref=%.5f v2=%.5f scalar8=%.5f\n", i, ref[i], O_auto[i], O_scalar[i]);
  }

  g_rows.push_back({std::string(c.name), H, G, D, c.total, c.window, c.sink,
                    c.smooth, ms_scalar, ms_base, ms_auto, l2_auto, ok});

  return ok ? 0 : 1;
}

// Markdown table for the perf report. Columns are fixed-config vs autotune on
// the SAME v2 kernel (NOT historical code): fix-scalar8 = force scalar @ 8
// splits; fix-def8 = force default impl @ 8 splits; v2 = autotune. This
// isolates the value of per-shape autotune over a fixed 8-split policy.
static void emit_markdown(int iters, const char* dev, int cus) {
  printf("<!-- device: %s | %d CUs | legacy_iters=%d (ignored; adaptive UT_TIMING counts) | per-decode-step latency (ms) | B=1 | fixed-config vs autotune on the v2 kernel (NOT historical code) -->\n\n",
         dev, cus, iters);
  // Speedup columns "v2 vs xxx" = fixed_ms / v2_ms (unified so >1 always = v2 faster).
  printf("| # | model / geometry | HpG | D | len | win | feat | fix-scalar8 (ms) | fix-def8 (ms) | v2 (ms) | v2 vs scalar8 | v2 vs def8 | result |\n");
  printf("|--:|---|--:|--:|--:|--:|:--|--:|--:|--:|--:|--:|:--|\n");
  int i = 1;
  for (const auto& r : g_rows) {
    const char* feat = r.sink ? "sink" : (r.smooth ? "smooth" : "-");
    printf("| %d | %s | %d | %d | %d | %d | %s | %.4f | %.4f | %.4f | %.2fx | %.2fx | %s |\n",
           i++, r.name.c_str(), r.H / r.G, r.D, r.len, r.window, feat,
           r.ms_fix_scalar8, r.ms_fix_def8, r.ms_v2, r.ms_fix_scalar8 / r.ms_v2,
           r.ms_fix_def8 / r.ms_v2, r.ok ? "PASS" : "FAIL");
  }
}

int main(int argc, char** argv) try {
  if (hipdnn_ep_test::timing::rankRequested()) {
    try {
      const auto rows = hipdnn_ep_test::timing::readRankRows("gqa/decode/Xfp16_Wfp16_Yfp16");
      for (size_t i = 0; i < rows.size(); ++i) {
        std::string integer_shape = rows[i].shape;
        const size_t scale_at = integer_shape.find("_scale");
        float explicit_scale = 0.f;
        if (scale_at != std::string::npos) {
          const std::string text = integer_shape.substr(scale_at + 6);
          char* end = nullptr;
          explicit_scale = std::strtof(text.c_str(), &end);
          if (text.empty() || *end || !std::isfinite(explicit_scale) || explicit_scale <= 0)
            throw std::invalid_argument("UT rank: invalid explicit decode scale");
          integer_shape.erase(scale_at);
        }
        const auto fields = hipdnn_ep_test::timing::rankShapeFields(integer_shape);
        auto value = [&](const char* name, int fallback = 0) {
          const auto it = fields.find(name); return it == fields.end() ? fallback : it->second;
        };
        Case c{"rank", value("B"), value("H"), value("G"), value("D"), value("cap", value("len")), value("len"), value("win"), value("sink"), value("smooth"), 0};
        c.capacity_explicit = fields.count("cap") != 0;
        c.custom_scale = explicit_scale;
        if (c.total < 1 || c.max_seq < c.total)
          throw std::invalid_argument("UT rank: invalid decode cache capacity");
        if (c.B <= 0 || c.H <= 0 || c.G <= 0 || c.H % c.G || c.D <= 0 ||
            case_shape(c) != rows[i].shape)
          throw std::invalid_argument("UT rank: malformed or unsupported GQA shape");
        if (run_case(c, 0, 1234u + static_cast<unsigned>(i), false, &rows[i])) return 1;
      }
      HIP_CHECK(hipDeviceSynchronize()); return 0;
    } catch (const std::exception& error) {
      std::fprintf(stderr, "UT rank: %s\n", error.what()); return 1;
    }
  }
  hipdnn_ep_test::timing::printTimingMode();
  int iters = 200;
  unsigned seed = 1234;
  bool all = false, verbose = false;
  Case single = {"custom", 1, 64, 8, 64, 8192, 8192, 0, 0, 0};
  bool have_single = false;
  std::string only_shape;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&](int& v) { if (i + 1 < argc) v = atoi(argv[++i]); };
    if (a == "--all") all = true;
    else if (a == "--verbose") verbose = true;
    else if (a == "--md") { g_md = true; all = true; }
    else if (a == "--fused") g_do_fused = true;
    else if (a == "--prod-only") g_prod_only = true;
    else if (a == "--only" && i + 1 < argc) { g_only = argv[++i]; all = true; }
    else if (a == "--only-shape" && i + 1 < argc) { only_shape = argv[++i]; all = true; }
    else if (a == "--iters") next(iters);
    else if (a == "--seed") { int s; next(s); seed = (unsigned)s; }
    else if (a == "--b") { next(single.B); have_single = true; }
    else if (a == "--h") { next(single.H); have_single = true; }
    else if (a == "--g") { next(single.G); have_single = true; }
    else if (a == "--d") { next(single.D); have_single = true; }
    else if (a == "--max-seq") { next(single.max_seq); single.capacity_explicit = true; have_single = true; }
    else if (a == "--total") { next(single.total); have_single = true; }
    else if (a == "--window") { next(single.window); have_single = true; }
    else if (a == "--sink") { next(single.sink); have_single = true; }
    else if (a == "--smooth") { next(single.smooth); have_single = true; }
    else if (a == "--copy") { next(single.copy); have_single = true; }
    else if (a == "--splits") { next(single.copy_splits); have_single = true; }
    else if (a == "--pad") { next(single.pad); have_single = true; }
    else if (a == "--stream-hb") { next(single.stream_hb); have_single = true; }
    else if (a == "--stream-splits") { next(single.stream_splits); have_single = true; }
    else if (a == "--stream-reject") { next(single.stream_reject); have_single = true; }
    else if (a == "--scale" && i+1<argc) { single.custom_scale=std::stof(argv[++i]); have_single=true; }
    else if (a == "--seq-lens" && i+1<argc) {
      std::istringstream values(argv[++i]);std::string value;
      while(std::getline(values,value,',')) single.sequence_override.push_back(std::stoi(value));
      have_single=true;
    }
  }

  if (have_single && !all && single.copy) {
    if (const char* error = gqaCopyInputError(single.B, single.H, single.G,
        single.D, single.max_seq, single.total, single.window,
        single.copy_splits, MAX_SPLITS)) {
      std::fprintf(stderr, "Invalid COPY input: %s\n", error);
      return 2;
    }
  }
  int dev = 0;
  HIP_CHECK(hipGetDevice(&dev));
  hipDeviceProp_t prop;
  HIP_CHECK(hipGetDeviceProperties(&prop, dev));
  if (!g_md)
    printf("Device: %s (%d CUs)  legacy_iters=%d (ignored; adaptive UT_TIMING counts)  max_splits=%d (PR438 baseline=%d)\n\n",
           prop.name, prop.multiProcessorCount, iters, MAX_SPLITS, BASELINE_SPLITS);

  int fails = 0;
  if (all || !have_single) {
    // B=1 single-stream decode. Categorical situations -- real models, a
    // geometry sweep over MHA (HpG==1) and GQA (HpG in {2,4,5,8,16}) x
    // head_dim in {64,96,128,256}, sliding-window/head-sink/smooth-softmax --
    // are all 19 named rows below and run at EVERY tier. kLens is the
    // typical-context-length list (widened to also cover a short/interactive
    // decode length, not just medium/long); COVERAGE only thins that
    // (tier3=all 4, tier2=3, tier1=1), NOT the full {512..32768}
    // context-length ladder.
    static const int kLens3[] = {128, 512, 2048, 8192};
    static const int kLens2[] = {128, 2048, 8192};
    static const int kLens1[] = {2048};
    const int coverage_tier = hipdnn_ep_test::resolveCoverageTier(argc, argv);
    const int* lens = coverage_tier == 1 ? kLens1
                     : coverage_tier == 2 ? kLens2
                                          : kLens3;
    const size_t n_lens = coverage_tier == 1 ? sizeof(kLens1) / sizeof(kLens1[0])
                        : coverage_tier == 2 ? sizeof(kLens2) / sizeof(kLens2[0])
                                             : sizeof(kLens3) / sizeof(kLens3[0]);
    std::vector<Case> full_cases;
    for (size_t li = 0; li < n_lens; ++li) {
      const int L = lens[li];
      // ---- Real models ----
      // gpt-oss-20b carries a learnable per-head attention SINK on ALL 24
      // layers; the layer TYPE alternates between full attention and a 128
      // sliding window. So "full"/"sliding" names the attention type, and
      // head_sink is present in BOTH -- it is NOT "full=smooth, sliding=sink".
      // full attention layer: HpG8 D64 + head_sink.
      full_cases.push_back({"gpt_oss-20b full",    1, 64,  8,  64, L, L,   0, 1, 0});
      // sliding-window layer: window 128 + head_sink.
      full_cases.push_back({"gpt_oss-20b sliding", 1, 64,  8,  64, L, L, 128, 1, 0});
      // smooth-softmax variant (sink logit fixed to 0): keeps the smooth path
      // under correctness coverage even though real gpt-oss ships head_sink.
      full_cases.push_back({"gpt_oss-20b smooth",  1, 64,  8,  64, L, L,   0, 0, 1});
      // llama-3.1-8b: H32 G8 (hpg4) D128.
      full_cases.push_back({"llama-3.1-8b",        1, 32,  8, 128, L, L,   0, 0, 0});
      // llama-3.2-1b: H32 G8 (hpg4) D64.
      full_cases.push_back({"llama-3.2-1b",        1, 32,  8,  64, L, L,   0, 0, 0});
      // qwen2.5-14b: H40 G8 (hpg5) D128 -- HpG=5 has no WMMA path (scalar).
      full_cases.push_back({"qwen2.5-14b",         1, 40,  8, 128, L, L,   0, 0, 0});
      // phi-3-mini: H32 G32 (MHA) D96 -- the D=96 split kernel. The -4k
      // variant ships a 2047-key sliding window.
      full_cases.push_back({"phi-3-mini",          1, 32, 32,  96, L, L,   0, 0, 0});
      full_cases.push_back({"phi-3-mini sliding",  1, 32, 32,  96, L, L, 2047, 0, 0});
      // ---- Geometry sweep: MHA (hpg1) x head_dim ----
      full_cases.push_back({"MHA hpg1 D64",        1, 16, 16,  64, L, L,   0, 0, 0});
      full_cases.push_back({"MHA hpg1 D128",       1, 16, 16, 128, L, L,   0, 0, 0});
      full_cases.push_back({"MHA hpg1 D256",       1,  8,  8, 256, L, L,   0, 0, 0});
      // ---- Geometry sweep: GQA HpG {2,8,16} and D256 ----
      full_cases.push_back({"GQA hpg2 D128",       1, 16,  8, 128, L, L,   0, 0, 0});
      full_cases.push_back({"GQA hpg8 D128",       1, 64,  8, 128, L, L,   0, 0, 0});
      full_cases.push_back({"GQA hpg16 D64",       1, 32,  2,  64, L, L,   0, 0, 0});
      full_cases.push_back({"GQA hpg4 D256",       1, 32,  8, 256, L, L,   0, 0, 0});
      // ---- D96 at GQA ratios (the D=96 kernel streams K/V per wave) ----
      full_cases.push_back({"GQA hpg4 D96",        1, 32,  8,  96, L, L,   0, 0, 0});
      full_cases.push_back({"GQA hpg8 D96 sink",   1, 64,  8,  96, L, L,   0, 1, 0});
      // ---- Per-key bias (key-padding mask), B=2 with batch 1 left-padded ----
      // Laguna-S: full layers H48 G8 (hpg6), sliding layers H72 G8 (hpg9,
      // d128 only) with a 512-key window.
      full_cases.push_back({"laguna-s full pad",    2, 48,  8, 128, L, L,   0, 0, 0, L / 4});
      full_cases.push_back({"laguna-s sliding",     1, 72,  8, 128, L, L, 512, 0, 0});
      full_cases.push_back({"laguna-s sliding pad", 2, 72,  8, 128, L, L, 512, 0, 0, L / 4});
      // The WMMA and D96 kernels apply the bias on their own paths.
      full_cases.push_back({"GQA hpg8 D64 pad",     2, 64,  8,  64, L, L,   0, 0, 0, L / 4});
      full_cases.push_back({"GQA hpg4 D96 pad",     2, 32,  8,  96, L, L,   0, 0, 0, L / 4});
      // -inf padding: the leading splits of batch 1 see only masked keys.
      full_cases.push_back({"laguna-s full pad -inf",    2, 48, 8, 128, L, L,   0, 0, 0, L / 4, -INFINITY});
      full_cases.push_back({"laguna-s sliding pad -inf", 2, 72, 8, 128, L, L, 512, 0, 0, L / 4, -INFINITY});
      full_cases.push_back({"GQA hpg8 D128 pad -3.4e38", 2, 64, 8, 128, L, L,   0, 0, 0, L / 4, -3.4e38f});
      full_cases.push_back({"GQA hpg4 D128 pad -inf",    2, 32, 8, 128, L, L,   0, 0, 0, L / 4, -INFINITY});
      full_cases.push_back({"GQA hpg8 D64 pad -inf",     2, 64, 8,  64, L, L,   0, 0, 0, L / 4, -INFINITY});
      full_cases.push_back({"GQA hpg4 D96 pad -inf",     2, 32, 8,  96, L, L,   0, 0, 0, L / 4, -INFINITY});
      full_cases.push_back({"GQA hpg4 D96 pad -3.4e38",  2, 32, 8,  96, L, L,   0, 0, 0, L / 4, -3.4e38f});
      // ---- Absorbed latent attention (Mistral-Small-4): one KV head of
      // 256 latent + 64 RoPE dims shared by 32 query heads ----
      full_cases.push_back({"mistral-small-4 mla", 1, 32,  1, 320, L, L,   0, 0, 0});
      // The latent cache as both K and V: the wide kernel then stages only K.
      Case shared_case{"mistral-small-4 mla shared", 1, 32, 1, 320, L, L, 0, 0, 0};
      shared_case.shared_kv = 1;
      full_cases.push_back(shared_case);
      // GLM-4.7-Flash: 512 latent + 64 RoPE dims shared by 20 query heads, so
      // the second head tile is partial. Only the shared cache fits in LDS.
      Case glm_case{"glm-4.7-flash mla shared", 1, 20, 1, 576, L, L, 0, 0, 0};
      glm_case.shared_kv = 1;
      full_cases.push_back(glm_case);
    }

    full_cases.push_back({"scalar-hpg3", 1, 12, 4, 64, 544, 513, 127, 0, 0, 0});
    for (int hpg : {4, 5, 6, 8}) {
      Case copy_case{"copy-history-append", 1, 2 * hpg, 2, 128, 528, 514, 0, 0, 0, 0};
      copy_case.copy = 1; copy_case.copy_splits = hpg == 4 ? 0 : 8;
      copy_case.sink = hpg == 6; copy_case.smooth = hpg == 6 || hpg == 8;
      full_cases.push_back(copy_case);
    }
    Case short_copy{"copy-short-history", 1, 8, 2, 128, 16, 2, 0, 0, 0, 0};
    short_copy.copy = 1; short_copy.copy_splits = 8; full_cases.push_back(short_copy);

    // Fixed at every tier: different visible windows, an empty request and
    // shared K/V exercise the rotated input actually used during timing.
    for (int dim : {128, 256}) {
      Case ragged{"shared-stream-ragged", 3, 12, 2, dim, 512, 257, 41, 0, 0, 0};
      ragged.stream_hb = dim == 128 ? 3 : 6;
      ragged.stream_splits = 16;
      ragged.sequence_override = {-1, 0, 256};
      full_cases.push_back(ragged);
      if (dim == 256) {
        ragged.name = "shared-stream-ragged-shared-kv";
        ragged.shared_kv = 1;
        full_cases.push_back(ragged);
      }
    }

    printf("coverage=%d -> running %zu gqa_decode cases; %zu length representatives plus fixed property representatives\n",
           coverage_tier, full_cases.size(), n_lens);
    size_t selected = 0;
    for (const Case& c : full_cases) {
      if (!only_shape.empty() && case_shape(c) != only_shape) continue;
      if (!g_only.empty() &&
          std::string(c.name).find(g_only) == std::string::npos)
        continue;
      ++selected;
      fails += run_case(c, iters, seed, verbose);
    }
    if (!only_shape.empty() && selected != 1) {
      std::fprintf(stderr, "--only-shape matched %zu cases at coverage=%d\n", selected, coverage_tier);
      return 1;
    }
  } else {
    fails += run_case(single, iters, seed, verbose);
  }

  if (g_md) emit_markdown(iters, prop.name, prop.multiProcessorCount);
  printf("%s%s (%d failing case(s))\n", g_md ? "\n" : "",
         fails == 0 ? "ALL PASS" : "FAILURES", fails);
  return fails == 0 ? 0 : 1;
} catch (const std::exception& error) {
  std::fprintf(stderr, "GQA UT failed: %s\n", error.what());
  return 1;
}
