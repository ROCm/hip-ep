/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

/*
 * Host-side XDNA2 NPU offload shim (see npu_kernels.h).
 *
 * Owns the XRT context (one per process), the instruction streams, and the
 * staging buffers shared between GPU and NPU, and drives the split GEMM: the
 * GPU computes the trailing output columns on the caller's (main) stream
 * while the NPU computes the leading 1024-column slices, row-blocked by the
 * fixed 4096-row program.
 *
 * Overlap design: A packing runs on a dedicated pack stream (it only reads A,
 * produced earlier on the main stream, and writes NPU staging), so NPU
 * launches gate on the pack event, not on the main stream's trailing GEMM.
 * Decodes run on a dedicated decode stream (each waits its own NPU run
 * host-side) and join the main stream with one event at the end. Each
 * (row-block, slice) pair gets its own C staging buffer so a launch never
 * overwrites a C stream a queued decode has not read yet.
 *
 * Staging buffers are xrt::bo HOST_ONLY allocations whose mappings are
 * hipHostRegister'd, but on Windows a GPU *kernel* must never touch a
 * registered XRT mapping: regwrite_test showed every kernel write faults with
 * "unspecified launch failure" (hipHostRegister reports success, yet the
 * pages stay kernel-inaccessible; the fault even surfaces one sync late).
 * Only SDMA transfers work across that boundary. A is packed on the CPU
 * straight into the mapping (the host blocks for A anyway, so the pack rides
 * on that wait and costs the GPU nothing); the weight slices are packed by a
 * GPU kernel into device scratch and SDMA-copied into the mapping once and
 * cached; C is SDMA-copied out of the mapping to device scratch for the
 * decode kernel. Windows is not coherent across that boundary either
 * (gpureg_test): the NPU does not see GPU writes to the mapping until
 * bo::sync(TO_DEVICE), and the GPU does not fully see NPU writes until
 * bo::sync(FROM_DEVICE), so every stage is synced on each transition. The
 * instruction stream is CPU-written and synced once at load.
 *
 * Without HIPDNN_EP_HAVE_XRT the shim compiles to stubs: the symbols must
 * exist because the runtime bitcode references them unconditionally.
 */

#include "npu_kernels.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// The device compilation pass of hipcc must not parse XRT headers or emit the
// host shim; only the host pass builds the real implementation.
#if defined(HIPDNN_EP_HAVE_XRT) && !defined(__HIP_DEVICE_COMPILE__)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "hip_custom_kernels.h"
#ifdef _WIN32
#define NOMINMAX     // windows.h min/max macros clash with std::min/std::max
#include <windows.h> // LoadLibraryA for the XRT preflight in Init()
#endif
#include "xrt/xrt_bo.h"
#include "xrt/xrt_device.h"
#include "xrt/xrt_hw_context.h"
#include "xrt/xrt_kernel.h"

// Build-time default runtime_k directory (forward-slash path), used when
// HIPDNN_EP_NPU_DIR is unset so the feature self-enables. Passed by CMake as
// -DHIPDNN_EP_NPU_DEFAULT_DIR=<path>; stringified here to a literal.
#define NPU_STR2(x) #x
#define NPU_STR(x) NPU_STR2(x)
#ifdef HIPDNN_EP_NPU_DEFAULT_DIR
#define NPU_DEFAULT_DIR NPU_STR(HIPDNN_EP_NPU_DEFAULT_DIR)
#else
#define NPU_DEFAULT_DIR ""
#endif

namespace {

constexpr int kOpcode = 3;        // mlir-aie launch convention
constexpr int kRows = 4096;       // fixed program M
constexpr int kSliceCols = 1024;  // fixed program N
constexpr int kNpuWaitMs = 10000; // per-launch timeout -> latch off
constexpr std::size_t kWeightCacheCap = 8ull << 30;

std::size_t StreamBytes(std::size_t rows, std::size_t cols) {
  return rows * cols / 8 * 9; // v8bfp16ebs8
}

struct Stage {
  xrt::bo bo;
  void *ptr = nullptr; // registered mapping (SDMA-visible, kernel-inaccessible)
  void *dev =
      nullptr;        // device scratch: kernels write/read this, memcpy bridges
  bool dirty = false; // GPU wrote mapping; NPU must not read until synced
};

struct Insts {
  xrt::bo bo;
  std::uint32_t words = 0;
};

// One submitted GEMM split awaiting its NPU completion + decode. The worker
// thread owns a job from submission until the decode has been enqueued and
// the main-stream gate flag is set, then it is done and its (parity) stages
// become reusable two calls later.
struct Job {
  std::vector<xrt::run> runs;
  std::vector<std::pair<Stage *, void *>> decodes; // C stage -> out column base
  bool direct_int4 = false;
  bool bounded_bfp = false;
  int ldc = 0;                                     // out row stride (N)
  int rows = 0;
  int reduction = 0;
  std::uint32_t seq = 0;
};

struct Npu {
  std::mutex mu;
  bool ready = false;
  bool disabled = false; // runtime failure: off for the process
  int submit_fails = 0;  // consecutive submit exceptions; latches disabled
  xrt::device device{0};
  xrt::hw_context *ctx = nullptr;
  xrt::kernel *kern = nullptr;
  int group_ops = 0;
  std::string dir;
  std::unordered_map<int, Insts> insts;
  std::unordered_map<int, Stage> a_stage;           // (rb, parity) by K
  std::unordered_map<int, Stage> c_stages;          // (shape,rb,slice,parity)
  std::unordered_map<std::uint64_t, Stage> weights; // Bptr ^ slice
  std::unordered_map<int, Stage> w_scratch; // uncached (shape,slice,par)
  std::size_t weight_bytes = 0;
  // Gate/up weight packs and their SDMA copies use pack_s in FIFO order.
  void *weight_pack_dev = nullptr;
  std::size_t weight_pack_bytes = 0;
  std::size_t bounded_weight_slots = 0;
  bool direct_active = false;
  std::unique_ptr<xrt::hw_context> direct_ctx;
  std::unique_ptr<xrt::kernel> direct_kern;
  Insts direct_insts;
  std::unordered_map<int, Stage> direct_weights;
  std::unordered_map<int, Stage> direct_metadata;
  Stage direct_metadata_upload;
  hipStream_t pack_s = nullptr;
  hipStream_t decode_s = nullptr;
  hipEvent_t ev_in = nullptr;   // main-stream inputs ready
  hipEvent_t ev_pack = nullptr; // latest A pack done on pack_s
  // --- async worker (WS3): run.wait + C sync + decode live off the host's
  // hook path so the NPU runtime hides under the GPU's trailing GEMM. The
  // main stream gates on flag_dev (set by the worker after its decode work
  // drains decode_s) via hipStreamWaitValue32(GTE, seq).
  std::mutex q_mu;
  std::condition_variable q_cv;
  std::deque<Job> jobs;
  std::uint32_t worker_done = 0;
  std::uint32_t seq = 0;
  std::uint32_t *flag_dev = nullptr;
  // Adaptive offload fraction f = npu/(gpu+npu): the fraction of output
  // columns to give the NPU so its work balances the GPU's trailing GEMM.
  // Measured once at init so the policy self-tunes across chips — near-parity
  // on Strix Halo (f~0.47) but a much larger f on a weaker Strix Point iGPU.
  double offload_frac = 0.52;
  int auto_slices = 0; // 1 = HIPDNN_EP_NPU_SLICES unset (adaptive)
};

Npu *g_npu = nullptr;
std::once_flag g_init_once;
int g_slices = 0;

// HIPDNN_EP_NPU_DEBUG=1: name every early return of npu_matmul_split (first
// 20) so a silent GPU-fallback can be diagnosed without a rebuild.
bool npu_dbg() {
  static const bool on = [] {
    const char *v = std::getenv("HIPDNN_EP_NPU_DEBUG");
    return v && *v && *v != '0';
  }();
  return on;
}
#define NPU_DBG(...)                                                           \
  do {                                                                         \
    if (npu_dbg()) {                                                           \
      static int budget = 20;                                                  \
      if (budget-- > 0)                                                        \
        fprintf(stderr, __VA_ARGS__);                                          \
    }                                                                          \
  } while (0)

bool RegisterGpu(void *ptr, std::size_t bytes) {
  return hipHostRegister(ptr, bytes, 0) == hipSuccess;
}

// Bridge device scratch -> mapping over SDMA; kernels must not touch the
// mapping itself (see file header). Runs on the staging stream so it orders
// after the pack kernel; the caller syncs TO_DEVICE before the NPU reads.
bool CopyToBo(Stage &s, std::size_t bytes, hipStream_t stream) {
  return hipMemcpyAsync(s.ptr, s.dev, bytes, hipMemcpyDeviceToHost, stream) ==
         hipSuccess;
}

// Bridge mapping -> device scratch over SDMA, after bo::sync(FROM_DEVICE)
// made the NPU's writes visible in the mapping.
bool CopyFromBo(Stage &s, std::size_t bytes, hipStream_t stream) {
  return hipMemcpyAsync(s.dev, s.ptr, bytes, hipMemcpyHostToDevice, stream) ==
         hipSuccess;
}

// gpureg_test: on Windows the NPU only observes GPU writes to a HOST_ONLY
// mapping after bo::sync(TO_DEVICE), and the reverse direction needs
// bo::sync(FROM_DEVICE) after the run completes. A throwing sync means the
// driver is in trouble: latch the NPU off.
bool SyncToNpu(Npu *n, Stage &s) {
  if (!s.dirty)
    return true;
  try {
    s.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    s.dirty = false;
    return true;
  } catch (const std::exception &e) {
    n->disabled = true;
    fprintf(stderr, "npu: sync-to-device failed (%s), NPU offload disabled\n",
            e.what());
    return false;
  }
}

bool SyncFromNpu(Npu *n, Stage &s) {
  try {
    s.bo.sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    return true;
  } catch (const std::exception &e) {
    n->disabled = true;
    fprintf(stderr, "npu: sync-from-device failed (%s), NPU offload disabled\n",
            e.what());
    return false;
  }
}

bool StageAlloc(Npu *n, Stage &s, std::size_t bytes, bool device_scratch = true) {
  // xrt::bo construction throws on OOM or run/bo pool exhaustion (seen at
  // slices=12 on this 32 GB unified-memory machine): degrade, never crash.
  try {
    s.bo = xrt::bo(n->device, bytes, XRT_BO_FLAGS_HOST_ONLY, n->group_ops);
    s.ptr = s.bo.map<void *>();
  } catch (const std::exception &e) {
    fprintf(stderr, "npu: stage alloc %zu B failed (%s)\n", bytes, e.what());
    return false;
  }
  if (device_scratch && hipMalloc(&s.dev, bytes) != hipSuccess) {
    s.dev = nullptr;
    return false;
  }
  if (!RegisterGpu(s.ptr, bytes)) {
    if (s.dev)
      hipFree(s.dev);
    s.dev = nullptr;
    return false;
  }
  return true;
}

// Worker thread body (WS3): for each submitted job, wait the NPU runs,
// copy+decode C on decode_s, then release the main-stream gate (flag=seq,
// stream-ordered after the decodes) and mark the job done. A run timeout or
// sync failure latches the NPU off but still releases the gate: the affected
// call's leading columns are stale, later calls fall back to the GPU path.
void WorkerLoop(Npu *n) {
  bool reported_completion = false;
  bool reported_direct_completion = false;
  bool reported_bounded_completion = false;
  for (;;) {
    Job job;
    {
      std::unique_lock<std::mutex> lk(n->q_mu);
      n->q_cv.wait(lk, [&] { return !n->jobs.empty(); });
      job = std::move(n->jobs.front());
      n->jobs.pop_front();
    }
    // The worker must never exit: a dead worker strands the gate flag and
    // every later hipStreamWaitValue32 on the main stream hangs. Swallow
    // everything, latch off, still release the gate for this job.
    bool failed = false;
    try {
      for (auto &r : job.runs) {
        const auto status = r.wait(std::chrono::milliseconds(kNpuWaitMs));
        if (status != ERT_CMD_STATE_COMPLETED) {
          n->disabled = true;
          fprintf(stderr,
                  "npu: launch failed with XRT state %d, NPU offload disabled\n",
                  static_cast<int>(status));
          failed = true;
          break;
        }
      }
      if (!failed) {
        for (auto &[cs, dst] : job.decodes) {
          // gpureg_test: wait() alone can leave the tail of the NPU's writes
          // unobservable; FROM_DEVICE sync then SDMA-copies C to device
          // scratch for the decode kernel (kernels must not touch mapping).
          if (!SyncFromNpu(n, *cs) ||
              !CopyFromBo(*cs, StreamBytes(kRows, kSliceCols), n->decode_s) ||
              hip_npu_decode_c(n->decode_s, cs->dev, dst, job.ldc,
                               kSliceCols) != 0) {
            failed = true;
            break;
          }
        }
      }
    } catch (const std::exception &e) {
      n->disabled = true;
      fprintf(stderr, "npu: worker exception (%s), NPU offload disabled\n",
              e.what());
      failed = true;
    } catch (...) {
      n->disabled = true;
      fprintf(stderr, "npu: worker unknown exception, NPU offload disabled\n");
      failed = true;
    }
    // Release the main-stream gate after the decode work on decode_s has
    // actually run (stream-ordered memset), then drain decode_s so the
    // parity stages this job touched are safe for the call two later.
    if (hipMemsetD32Async(n->flag_dev, job.seq, 1, n->decode_s) != hipSuccess ||
        hipStreamSynchronize(n->decode_s) != hipSuccess) {
      n->disabled = true;
      fprintf(stderr, "npu: decode stream failed, NPU offload disabled\n");
      failed = true;
    }
    bool &reported = job.direct_int4 ? reported_direct_completion
                       : job.bounded_bfp ? reported_bounded_completion
                                         : reported_completion;
    if (!reported && !failed && !job.runs.empty() &&
        job.runs.size() == job.decodes.size()) {
      reported = true;
      fprintf(stderr,
              "npu: %sfirst split completed: M=%d N=%d K=%d launches=%zu\n",
              job.direct_int4 ? "direct INT4 " : job.bounded_bfp ? "bounded BFP " : "",
              job.rows, job.ldc, job.reduction, job.runs.size());
    }
    {
      std::lock_guard<std::mutex> lk(n->q_mu);
      n->worker_done = job.seq;
    }
    n->q_cv.notify_all();
  }
}

bool LoadInsts(Npu *n, int K) {
  char name[128];
  std::snprintf(name, sizeof(name), "insts_4096x%dx1024_128x64x128.txt", K);
  const std::string path = n->dir + "\\" + name;
  std::FILE *f = std::fopen(path.c_str(), "rb");
  if (!f)
    return false;
  std::fseek(f, 0, SEEK_END);
  const auto size = static_cast<std::size_t>(std::ftell(f));
  std::fseek(f, 0, SEEK_SET);
  std::string buf(size, '\0');
  const bool ok = size % 4 == 0 && std::fread(buf.data(), 1, size, f) == size;
  std::fclose(f);
  if (!ok)
    return false;
  Insts in;
  in.bo =
      xrt::bo(n->device, size, XCL_BO_FLAGS_CACHEABLE, n->kern->group_id(1));
  std::memcpy(in.bo.map<void *>(), buf.data(), size);
  in.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
  in.words = static_cast<std::uint32_t>(size / 4);
  n->insts.emplace(K, std::move(in));
  return true;
}

// Estimate the GPU's int4-WMMA rate from its CU count (calibrated on Strix
// Halo: 20 reported CUs -> ~31 TF/s => ~1.55 TF/s per CU; the same WMMA
// kernel scales with CU count across RDNA3.5 parts). Then measure the NPU
// rate with probe launches and set the balanced offload fraction
// f = npu/(gpu+npu): the column fraction whose NPU runtime matches the GPU's
// trailing GEMM, clamped so the split is never worse than balanced (see the
// clamp comment below); a weaker iGPU hides proportionally more of the NPU's
// work under its longer shadow within that cap.
void ProbeOffloadFrac(Npu *n) {
  int cu = 0;
  if (hipDeviceGetAttribute(&cu, hipDeviceAttributeMultiprocessorCount, 0) !=
          hipSuccess ||
      cu <= 0)
    cu = 20;
  // 1.55 TF/s per CU: calibrated on Strix Halo (20 reported CUs -> ~31 TF/s
  // measured for the stride WMMA GEMM; the kernel scales with CU count).
  const double gpu_tflops = 1.55 * cu;
  double npu_tflops = 27.7; // nominal fallback
  if (LoadInsts(n, 5120)) {
    const Insts &in = n->insts.at(5120);
    const std::size_t ab = StreamBytes(kRows, 5120),
                      bb = StreamBytes(kSliceCols, 5120),
                      cb = StreamBytes(kRows, kSliceCols);
    try {
      xrt::bo A(n->device, ab, XRT_BO_FLAGS_HOST_ONLY, n->group_ops);
      xrt::bo B(n->device, bb, XRT_BO_FLAGS_HOST_ONLY, n->group_ops);
      xrt::bo C(n->device, cb, XRT_BO_FLAGS_HOST_ONLY, n->group_ops);
      std::memset(A.map<void *>(), 0, ab);
      std::memset(B.map<void *>(), 0, bb);
      A.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      B.sync(XCL_BO_SYNC_BO_TO_DEVICE);
      // Time each launch and keep the FASTEST: the mean over cold launches is
      // dominated by AIE power ramp and any concurrent AIE tenant (measured:
      // mean-based probe varied 2x across runs, swinging slices 8->5). The
      // min is the uncontended rate, which is what the split ratio wants.
      const int kProbe = 6;
      double ms = 1e30;
      for (int i = 0; i < kProbe; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        xrt::run r = (*n->kern)(kOpcode, in.bo, in.words, A, B, C);
        r.wait(std::chrono::milliseconds(kNpuWaitMs));
        double d = std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - t0)
                       .count();
        if (d < ms)
          ms = d;
      }
      if (ms > 0.01 && ms < 1e29)
        npu_tflops = 2.0 * kRows * kSliceCols * 5120 / (ms * 1e9);
    } catch (const std::exception &) {
      // keep nominal npu_tflops
    }
  }
  double f = npu_tflops / (gpu_tflops + npu_tflops);
  // Clamp: adaptive may REDUCE below the balanced point (overrun would expose
  // the NPU wait) but must never exceed ~0.52 — the staging footprint of more
  // than 8 gate/up slices exceeded this unified-memory host's page-in budget
  // (0xc01e0200 submit failures that also starved the GPU allocator). A
  // weaker iGPU therefore benefits by other shapes taking a bigger share,
  // not by pushing gate/up past its known-good footprint.
  n->offload_frac = f < 0.30 ? 0.30 : (f > 0.52 ? 0.52 : f);
  fprintf(stderr, "npu: rates gpu=%.1f npu=%.1f TF/s -> offload_frac=%.2f\n",
          gpu_tflops, npu_tflops, n->offload_frac);
}

Npu *Init() {
  // HIPDNN_EP_NPU_SLICES: unset or "auto" => adaptive (on by default); "0" =>
  // off; a positive integer => fixed global cap on slices per shape.
  const char *slices_env = std::getenv("HIPDNN_EP_NPU_SLICES");
  const bool auto_mode =
      !slices_env || !*slices_env || std::string(slices_env) == "auto";
  g_slices = auto_mode ? 9999 : std::atoi(slices_env); // 9999 = no cap
  if (g_slices <= 0)
    return nullptr;
  // Resolve the runtime_k directory: env > build-time default > a runtime_k
  // folder next to this dll. The co-located fallback is what makes a CI
  // artifact self-contained: the baked default is an absolute path on the
  // build runner and meaningless on test machines.
  const char *dir_env = std::getenv("HIPDNN_EP_NPU_DIR");
  std::string dir = (dir_env && *dir_env) ? dir_env : NPU_DEFAULT_DIR;
#ifdef _WIN32
  auto has_xclbin = [](const std::string &d) {
    const std::string p = d + "\\final_4096xKx1024_128x64x128.xclbin";
    return ::GetFileAttributesA(p.c_str()) != INVALID_FILE_ATTRIBUTES;
  };
  if (!dir.empty() && !has_xclbin(dir))
    dir.clear(); // stale path from another machine: prefer co-located copy
  if (dir.empty()) {
    char mod[MAX_PATH] = "";
    HMODULE self = nullptr;
    if (::GetModuleHandleExA(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            reinterpret_cast<LPCSTR>(&Init), &self) &&
        ::GetModuleFileNameA(self, mod, MAX_PATH) > 0) {
      char *last = std::max(std::strrchr(mod, '\\'), std::strrchr(mod, '/'));
      if (last) {
        *last = '\0';
        std::string own = std::string(mod) + "\\runtime_k";
        if (has_xclbin(own))
          dir = own;
      }
    }
  }
#endif
  if (dir.empty()) {
    fprintf(stderr,
            "npu: no runtime_k dir (env, default or co-located), NPU offload "
            "off\n");
    return nullptr;
  }
  // XRT is delay-linked (CMake /DELAYLOAD), so this dll loads fine without
  // xrt_coreutil.dll (no XDNA driver installed). The first XRT call would
  // then fault, so pre-load it here: a machine without XRT must degrade to
  // "NPU off", not a broken process. make_unique<Npu>() must be INSIDE the
  // try: the xrt::device member ctor throws on hosts with no XDNA device.
  std::unique_ptr<Npu> n;
  try {
#ifdef _WIN32
    if (!::LoadLibraryA("xrt_coreutil.dll")) {
      fprintf(stderr, "npu: xrt_coreutil.dll not available, NPU offload off\n");
      return nullptr;
    }
#endif
    n = std::make_unique<Npu>();
    n->dir = dir;
    const std::string xclbin_path =
        n->dir + "\\final_4096xKx1024_128x64x128.xclbin";
    xrt::xclbin xclbin{xclbin_path};
    n->device.register_xclbin(xclbin);
    n->ctx = new xrt::hw_context(n->device, xclbin.get_uuid());
    const std::string kname = xclbin.get_kernels().empty()
                                  ? std::string("MLIR_AIE")
                                  : xclbin.get_kernels().at(0).get_name();
    n->kern = new xrt::kernel(*n->ctx, kname);
    n->group_ops = n->kern->group_id(3);
    int can_wait = 0;
    if (hipDeviceGetAttribute(&can_wait,
                              hipDeviceAttributeCanUseStreamWaitValue,
                              0) != hipSuccess ||
        can_wait == 0) {
      fprintf(stderr, "npu: stream wait-value unsupported, NPU offload off\n");
      return nullptr;
    }
    if (hipStreamCreateWithFlags(&n->pack_s, hipStreamNonBlocking) !=
            hipSuccess ||
        hipStreamCreateWithFlags(&n->decode_s, hipStreamNonBlocking) !=
            hipSuccess ||
        hipEventCreateWithFlags(&n->ev_in, hipEventDisableTiming) !=
            hipSuccess ||
        hipEventCreateWithFlags(&n->ev_pack, hipEventDisableTiming) !=
            hipSuccess ||
        hipMalloc(&n->flag_dev, 4) != hipSuccess)
      return nullptr;
    if (hipMemset(n->flag_dev, 0, 4) != hipSuccess)
      return nullptr;
    n->ready = true;
    std::thread(WorkerLoop, n.get()).detach();
    n->auto_slices = auto_mode ? 1 : 0;
    if (n->auto_slices)
      ProbeOffloadFrac(n.get());
  } catch (const std::exception &e) {
    fprintf(stderr, "npu: init failed (%s), NPU offload off\n", e.what());
    return nullptr;
  }
  Npu *out = n.release();
  g_npu = out;
  fprintf(stderr, "npu: XDNA2 offload ready, %s, dir=%s\n",
          auto_mode ? "auto" : "fixed-slices", dir.c_str());
  return out;
}

} // namespace

extern "C" int hipdnn_ep_npu_enabled(void) {
  std::call_once(g_init_once, [] { Init(); });
  return g_npu && !g_npu->disabled ? 1 : 0;
}

// --- split GEMM driver ---

namespace {

// Experimental Q4 program. Metadata uses two copies of FP16 (scale, zero)
// pairs to meet the shim DMA's 32-bit stride requirement for K/64 tiles.
bool LoadDirectInt4(Npu *n) {
  if (n->direct_kern)
    return true;
  const char *override_dir = std::getenv("HIPDNN_EP_NPU_DIRECT_DIR");
  const std::string dir = override_dir ? override_dir : n->dir + "/../runtime_q4";
  std::FILE *file = std::fopen((dir + "/direct.txt").c_str(), "rb");
  if (!file)
    return false;
  std::fseek(file, 0, SEEK_END);
  const long length = std::ftell(file);
  std::rewind(file);
  std::vector<std::uint32_t> words(length > 0 ? length / 4 : 0);
  const bool read_ok = length > 0 && length % 4 == 0 &&
                      std::fread(words.data(), 4, words.size(), file) == words.size();
  std::fclose(file);
  if (!read_ok)
    return false;
  try {
    xrt::xclbin binary(dir + "/direct.xclbin");
    n->device.register_xclbin(binary);
    auto context = std::make_unique<xrt::hw_context>(n->device, binary.get_uuid());
    auto kernel = std::make_unique<xrt::kernel>(*context, "MLIR_AIE");
    Insts insts;
    insts.bo = xrt::bo(n->device, length, XCL_BO_FLAGS_CACHEABLE, kernel->group_id(1));
    std::memcpy(insts.bo.map<void *>(), words.data(), length);
    insts.bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
    insts.words = static_cast<std::uint32_t>(words.size());
    n->direct_insts = std::move(insts);
    n->direct_ctx = std::move(context);
    n->direct_kern = std::move(kernel);
    return true;
  } catch (const std::exception &error) {
    fprintf(stderr, "npu: direct INT4 load failed (%s)\n", error.what());
    return false;
  }
}

Stage *DirectWeightFor(Npu *n, hipStream_t stream, const void *B,
                       const void *scales, const void *zeros, int slice, bool pack) {
  const int key = static_cast<int>((n->seq + 1) & 1u) * 16 + slice;
  auto it = n->direct_weights.find(key);
  if (!pack)
    return it == n->direct_weights.end() ? nullptr : &it->second;
  constexpr std::size_t weight_bytes = kSliceCols * 5120 / 2;
  constexpr std::size_t elements = kSliceCols * (5120 / 128);
  constexpr std::size_t metadata_bytes = elements * 8;
  if (it == n->direct_weights.end()) {
    Stage weight, metadata;
    if (!StageAlloc(n, weight, weight_bytes, false))
      return nullptr;
    if (!StageAlloc(n, metadata, metadata_bytes, false)) {
      hipHostUnregister(weight.ptr);
      return nullptr;
    }
    n->direct_metadata.emplace(key, std::move(metadata));
    it = n->direct_weights.emplace(key, std::move(weight)).first;
    if (std::getenv("HIPDNN_EP_NPU_MEMORY"))
      fprintf(stderr, "npu: direct pool slots=%zu weight_bytes=%zu metadata_bytes=%zu\n",
              n->direct_weights.size(), n->direct_weights.size() * weight_bytes,
              n->direct_weights.size() * metadata_bytes);
  }
  Stage &weight = it->second;
  Stage &metadata = n->direct_metadata.at(key);
  // Copy each original metadata tensor contiguously. A two-byte-wide
  // hipMemcpy2D performs poorly on Windows for tens of thousands of rows.
  // The shared upload mapping is CPU-only after this stream has drained.
  if (!n->direct_metadata_upload.ptr &&
      !StageAlloc(n, n->direct_metadata_upload, elements * 4, false))
    return nullptr;
  auto *upload = static_cast<std::uint16_t *>(n->direct_metadata_upload.ptr);
  bool ok = hipMemcpyAsync(weight.ptr,
      static_cast<const std::uint8_t *>(B) + slice * weight_bytes,
      weight_bytes, hipMemcpyDeviceToHost, stream) == hipSuccess;
  if (ok)
    ok = hipMemcpyAsync(upload,
        static_cast<const std::uint16_t *>(scales) + slice * elements,
        elements * 2, hipMemcpyDeviceToHost, stream) == hipSuccess;
  if (ok && zeros)
    ok = hipMemcpyAsync(upload + elements,
        static_cast<const std::uint16_t *>(zeros) + slice * elements,
        elements * 2, hipMemcpyDeviceToHost, stream) == hipSuccess;
  const bool drained = hipStreamSynchronize(stream) == hipSuccess;
  if (!ok || !drained)
    return nullptr;
  auto *target = static_cast<std::uint16_t *>(metadata.ptr);
  for (std::size_t i = 0; i < elements; ++i) {
    const std::uint16_t zero = zeros ? upload[elements + i] : 0x4800;
    for (int copy = 0; copy < 2; ++copy) {
      target[copy * elements * 2 + i * 2] = upload[i];
      target[copy * elements * 2 + i * 2 + 1] = zero;
    }
  }
  weight.dirty = metadata.dirty = true;
  return &weight;
}

// bfp16 B stream for one weight slice. Cached mode (scratch_key < 0): pack
// once per (weight pointer, slice) and keep it — gate/up slices are 5.77 MB
// and the whole model's set is 5.9 GB, which fits the budget. Scratch mode
// (scratch_key >= 0, parity-dedicated): repack into a fixed stage every call
// — down_proj slices are 20 MB and caching them would add 2.5 GB and OOM the
// 32 GB unified budget (measured: video memory manager page-in failure).
// The parity in scratch_key keeps call L's repack off call L-2's in-flight
// NPU reads; pack=false only looks the stage up (no repack).
Stage *WeightSliceFor(Npu *n, void *stream, const void *B, const void *scales,
                      const void *zeros, int K, int block_size, int slice,
                      int scratch_key, bool pack = true) {
  if (n->direct_active)
    return DirectWeightFor(n, static_cast<hipStream_t>(stream), B, scales, zeros,
                           slice, pack);
  const std::size_t bytes = StreamBytes(kSliceCols, K);
  // Scratch keys below 128 belong to shape 0 (gate/up), indexed by slice
  // and call parity. Down projection keeps its own device scratch per slot.
  const bool bounded = scratch_key >= 0 && scratch_key < 128;
  const bool shared_pack = scratch_key < 0 || bounded;
  if (pack && shared_pack) {
    if (!n->weight_pack_dev) {
      if (hipMalloc(&n->weight_pack_dev, bytes) != hipSuccess)
        return nullptr;
      n->weight_pack_bytes = bytes;
    }
    if (bytes > n->weight_pack_bytes)
      return nullptr;
  }
  const std::uint64_t key = reinterpret_cast<std::uintptr_t>(B) * 31u +
                            static_cast<std::uint32_t>(slice);
  Stage pending;
  Stage *slot = nullptr;
  if (scratch_key >= 0) {
    auto it = n->w_scratch.find(scratch_key);
    if (it == n->w_scratch.end()) {
      if (!pack)
        return nullptr;
      Stage s;
      if (!StageAlloc(n, s, bytes, !bounded))
        return nullptr;
      slot = &n->w_scratch.emplace(scratch_key, std::move(s)).first->second;
      if (bounded) {
        ++n->bounded_weight_slots;
        if (std::getenv("HIPDNN_EP_NPU_MEMORY"))
          fprintf(stderr, "npu: bounded BFP pool slots=%zu xrt_bytes=%zu hip_pack_bytes=%zu\n",
                  n->bounded_weight_slots, n->bounded_weight_slots * bytes,
                  n->weight_pack_bytes);
      }
    } else {
      slot = &it->second;
    }
    if (!pack)
      return slot;
  } else {
    auto it = n->weights.find(key);
    if (it != n->weights.end())
      return &it->second;
    if (!pack)
      return nullptr;
    if (n->weight_bytes + bytes > kWeightCacheCap) {
      n->disabled = true;
      fprintf(stderr,
              "npu: weight cache cap reached (%zu GB), NPU offload disabled\n",
              kWeightCacheCap >> 30);
      return nullptr;
    }
    if (!StageAlloc(n, pending, bytes, false))
      return nullptr;
    slot = &pending;
  }
  void *pack_dev = shared_pack ? n->weight_pack_dev : slot->dev;
  const int ngk = K / block_size;
  const int rc = hip_npu_pack_b_q4(
      stream,
      static_cast<const std::uint8_t *>(B) +
          static_cast<std::size_t>(slice) * kSliceCols * (K / 2),
      static_cast<const __half *>(scales) +
          static_cast<std::size_t>(slice) * kSliceCols * ngk,
      zeros ? static_cast<const __half *>(zeros) +
                  static_cast<std::size_t>(slice) * kSliceCols * ngk
            : nullptr,
      K, block_size, pack_dev);
  if (rc != 0 ||
      hipMemcpyAsync(slot->ptr, pack_dev, bytes, hipMemcpyDeviceToHost,
                     static_cast<hipStream_t>(stream)) != hipSuccess) {
    // The failed pack may already have queued work. Drain it before releasing
    // its destination or letting a fallback consume the original inputs.
    hipStreamSynchronize(static_cast<hipStream_t>(stream));
    if (!bounded)
      hipHostUnregister(slot->ptr);
    if (scratch_key >= 0 && !bounded) {
      hipFree(slot->dev);
      n->w_scratch.erase(scratch_key);
    }
    return nullptr;
  }
  slot->dirty = true;
  if (scratch_key < 0) {
    // Publish only after both the pack and the ordered copy were enqueued.
    // The caller drains pack_s and syncs this BO before launching any reader.
    slot = &n->weights.emplace(key, std::move(pending)).first->second;
    n->weight_bytes += bytes;
    if (std::getenv("HIPDNN_EP_NPU_MEMORY") &&
        (n->weights.size() == 1 || n->weights.size() % 128 == 0))
      fprintf(stderr,
              "npu: cached weights slices=%zu xrt_bytes=%zu hip_pack_bytes=%zu\n",
              n->weights.size(), n->weight_bytes, n->weight_pack_bytes);
  }
  return slot;
}

Stage *AStageFor(Npu *n, int key, int K) {
  auto it = n->a_stage.find(key);
  if (it != n->a_stage.end())
    return &it->second;
  Stage s;
  if (!StageAlloc(n, s, StreamBytes(kRows, K)))
    return nullptr;
  auto res = n->a_stage.emplace(key, std::move(s));
  return &res.first->second;
}

Stage *CStageFor(Npu *n, int idx) {
  auto it = n->c_stages.find(idx);
  if (it != n->c_stages.end())
    return &it->second;
  Stage s;
  if (!StageAlloc(n, s, StreamBytes(kRows, kSliceCols)))
    return nullptr;
  return &n->c_stages.emplace(idx, std::move(s)).first->second;
}

} // namespace

extern "C" int npu_matmul_split(void *stream, const void *A, const void *B,
                                const void *scales_f16, const void *zeros_f16,
                                void *out, int M, int N, int K,
                                int block_size) {
  std::call_once(g_init_once, [] { Init(); });
  Npu *n = g_npu;
  if (!n || n->disabled) {
    NPU_DBG("npu dbg: disabled/no-npu, M=%d N=%d K=%d\n", M, N, K);
    return -1;
  }
  // WS4 allow-list (27B). Per-shape slice cap keeps NPU work under the GPU
  // trailing-GEMM shadow: at measured rates (GPU ~31 TF/s, NPU ~27.7 TF/s)
  // the break-even is ~0.52 of the columns (K-independent, since both scale
  // with K). HIPDNN_EP_NPU_SLICES stays the global cap. shape_id 0 (gate/up)
  // caches its weight slices; every other shape repacks per call (scratch)
  // because caching them all would blow the 32 GB unified budget.
  int shape_id;
  if (N == 17408 && K == 5120)
    shape_id = 0; // FFN gate/up
  else if (N == 5120 && K == 17408)
    shape_id = 1; // FFN down
  else if (N == 12288 && K == 5120)
    shape_id = 2; // full-attn q_proj
  else if (N == 5120 && K == 6144)
    shape_id = 3; // full-attn o_proj + linear-attn out_proj
  else if (N == 10240 && K == 5120)
    shape_id = 4; // linear-attn in_proj (qkvz)
  else if (N == 6144 && K == 5120)
    shape_id = 5; // linear-attn in_proj (z)
  else
    return -1;
  // Physical break-even (rate ratio) plus per-shape accuracy caps: down_proj
  // and the attention/linear-attn projections requant activations to
  // bfp16ebs8, which costs PPL; caps are tuned by the accuracy gate.
  // Physical break-even (rate ratio) plus per-shape accuracy/memory caps.
  // Attention/linear-attn shapes (2-5) are DISABLED: caching them OOMs the
  // 32 GB unified budget (0xc01e0200 page-in failure on top of the 5.9 GB
  // gate/up cache) and scratch-repacking them every call saturates the pack
  // stream (measured TTFT 74 s). down_proj (1) is capped to 1 slice for PPL.
  static const int kAccCap[] = {99, 1, 0, 0, 0, 0};
  const int slices =
      std::min({g_slices, static_cast<int>(n->offload_frac * (N / kSliceCols)),
                kAccCap[shape_id]});
  const int s0 = slices * kSliceCols;
  NPU_DBG("npu dbg: hit N=%d K=%d M=%d bs=%d slices=%d\n", N, K, M, block_size,
          slices);
  if (slices <= 0 || s0 >= N || M < kRows || N % kSliceCols != 0 ||
      K % 64 != 0 || block_size <= 0 || K % block_size != 0) {
    NPU_DBG("npu dbg: shape reject M=%d N=%d K=%d bs=%d s0=%d\n", M, N, K,
            block_size, s0);
    return -1;
  }
  std::lock_guard<std::mutex> lock(n->mu);
  if (n->disabled) {
    NPU_DBG("npu dbg: disabled under lock\n");
    return -1;
  }
  if (!n->insts.count(K) && !LoadInsts(n, K)) {
    NPU_DBG("npu dbg: LoadInsts(K=%d) failed\n", K);
    return -1;
  }
  const char *direct_env = std::getenv("HIPDNN_EP_NPU_DIRECT_INT4");
  n->direct_active = shape_id == 0 && block_size == 128 &&
                     direct_env && std::strcmp(direct_env, "1") == 0;
  if (n->direct_active && !LoadDirectInt4(n))
    return -1;
  const char *bounded_env = std::getenv("HIPDNN_EP_NPU_BOUNDED_BFP");
  const bool bounded_bfp = shape_id == 0 && !n->direct_active &&
                           bounded_env && std::strcmp(bounded_env, "1") == 0;
  const Insts &insts = n->direct_active ? n->direct_insts : n->insts.at(K);
  // NPU_DBG timing breakdown (first 20 calls): host-side phase waits.
  const auto NowMs = [] {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  };
  const double t0 = NowMs();
  double t_gate = 0, t_pack = 0, t_sync = 0;

  const int ngk = K / block_size;
  const int nb = M / kRows;
  const int rem = M % kRows;
  const auto *hA = static_cast<const __half *>(A);
  auto *hOut = static_cast<__half *>(out);
  const auto *hScales = static_cast<const __half *>(scales_f16);
  const auto *hZeros = static_cast<const __half *>(zeros_f16);

  // WS3 gate: A/C stages are double-buffered by call parity, so the
  // same-parity call two back must be fully processed (runs waited, C
  // decoded) before this call repacks them. In steady state the worker is
  // far ahead and this never blocks.
  const std::uint32_t seq = n->seq + 1;
  const int par = static_cast<int>(seq & 1u);
  {
    std::unique_lock<std::mutex> lk(n->q_mu);
    n->q_cv.wait(lk, [&] { return n->worker_done + 2 >= seq || n->disabled; });
  }
  if (n->disabled) {
    NPU_DBG("npu dbg: disabled at gate\n");
    return -1;
  }
  t_gate = NowMs();

  const auto wkey = [&](int j) {
    return shape_id == 1 || bounded_bfp ? (shape_id * 64 + j) * 2 + par : -1;
  };
  const auto pack_weights = [&] {
    for (int j = 0; j < slices; ++j) {
      if (!WeightSliceFor(n, n->pack_s, B, scales_f16, zeros_f16, K, block_size,
                          j, wkey(j))) {
        (void)hipStreamSynchronize(n->pack_s);
        NPU_DBG("npu dbg: weight slice %d pack failed/capped\n", j);
        return false;
      }
    }
    return true;
  };
  // The main stream produces A and may also initialize the FP16 quantization
  // metadata on first use. (decode_s needs no ordering: the worker only
  // enqueues decodes after the runs completed, and decode writes regions of
  // `out` disjoint from the trailing GEMM.)
  if (hipEventRecord(n->ev_in, static_cast<hipStream_t>(stream)) !=
          hipSuccess ||
      hipStreamWaitEvent(n->pack_s, n->ev_in, 0) != hipSuccess) {
    NPU_DBG("npu dbg: ev_in record/wait failed\n");
    return -1;
  }
  // Queue bounded weight work ahead of the large trailing GPU GEMM. The
  // input event protects the metadata and the parity wait protects the pool.
  if (bounded_bfp && !pack_weights())
    return -1;

  // 1. GPU: trailing columns [s0, N) for every row (contiguous B prefix).
  const int rc = hip_matmul_nbits_u4_wmma_stride(
      stream, /*cfg=*/-1, M, N - s0, K, block_size, A, K,
      static_cast<const std::uint8_t *>(B) +
          static_cast<std::size_t>(s0) * (K / 2),
      hScales + static_cast<std::size_t>(s0) * ngk,
      hZeros ? hZeros + static_cast<std::size_t>(s0) * ngk : nullptr, hOut + s0,
      N, /*b_row_bytes=*/0);
  if (rc != 0) {
    if (bounded_bfp)
      (void)hipStreamSynchronize(n->pack_s);
    NPU_DBG("npu dbg: trailing GEMM rc=%d (M=%d N-s0=%d K=%d)\n", rc, M, N - s0,
            K);
    return -1; // nothing written yet: clean fallback
  }
  // 2. GPU: leading columns for the partial row block, if any.
  if (rem != 0) {
    const int rc2 = hip_matmul_nbits_u4_wmma_stride(
        stream, /*cfg=*/-1, rem, s0, K, block_size,
        hA + static_cast<std::size_t>(nb) * kRows * K, K, B, hScales, hZeros,
        hOut + static_cast<std::size_t>(nb) * kRows * N, N, /*b_row_bytes=*/0);
    if (rc2 != 0) {
      if (bounded_bfp)
        (void)hipStreamSynchronize(n->pack_s);
      NPU_DBG("npu dbg: remainder GEMM rc=%d (rem=%d)\n", rc2, rem);
      return 1; // trailing columns already written: caller redoes the GEMM
    }
  }
  // 3. Weight slices. gate/up: packed once per weight pointer and cached;
  // down_proj: repacked every call into parity-dedicated scratch (too big to
  // cache, see WeightSliceFor). Packed on the pack stream, which already
  // waits on ev_in, so the host does not have to drain the main stream's
  // trailing GEMM before the first launch.
  // Scratch (repack-per-call) only for down_proj: its 20 MB slices are too
  // big to cache but it is a single large GEMM so the repack amortizes.
  // Attention shapes must be CACHED — repacking them every call across 64
  // layers saturates the pack stream (measured: pack_wait 100-213 ms/call,
  // TTFT 74 s). shape_id 1 is the sole scratch shape.
  if (!bounded_bfp && !pack_weights())
    return 1;
  // 4. Pack every row block on the pack stream so NPU launches never wait on
  //    the main stream's trailing GEMM. Parity keeps call L+2's packing off
  //    call L's in-flight NPU reads.
  for (int rb = 0; rb < nb; ++rb) {
    Stage *ar = AStageFor(n, (K * 64 + rb) * 2 + par, K);
    if (!ar) {
      (void)hipStreamSynchronize(n->pack_s);
      NPU_DBG("npu dbg: A stage alloc failed rb=%d\n", rb);
      return 1;
    }
    if (hip_npu_pack_a_f16(n->pack_s,
                           hA + static_cast<std::size_t>(rb) * kRows * K, K, K,
                           ar->dev) != 0 ||
        !CopyToBo(*ar, StreamBytes(kRows, K), n->pack_s)) {
      (void)hipStreamSynchronize(n->pack_s);
      NPU_DBG("npu dbg: pack_a failed rb=%d\n", rb);
      return 1;
    }
    ar->dirty = true;
  }
  if (hipEventRecord(n->ev_pack, n->pack_s) != hipSuccess ||
      hipEventSynchronize(n->ev_pack) != hipSuccess) {
    (void)hipStreamSynchronize(n->pack_s);
    n->disabled = true;
    NPU_DBG("npu dbg: pack event sync failed\n");
    return 1;
  }
  t_pack = NowMs();
  // GPU writes to the staging mappings are only visible to the NPU after
  // bo::sync (Windows); ev_pack guarantees the packs themselves finished.
  for (int rb = 0; rb < nb; ++rb)
    if (!SyncToNpu(n, *AStageFor(n, (K * 64 + rb) * 2 + par, K))) {
      NPU_DBG("npu dbg: TO_DEVICE sync A rb=%d failed\n", rb);
      return 1;
    }
  for (int j = 0; j < slices; ++j) {
    Stage *ws = WeightSliceFor(n, n->pack_s, B, scales_f16, zeros_f16, K,
                               block_size, j, wkey(j), /*pack=*/false);
    if (!ws || !SyncToNpu(n, *ws) ||
        (n->direct_active && !SyncToNpu(n, n->direct_metadata.at(par * 16 + j)))) {
      NPU_DBG("npu dbg: TO_DEVICE sync weight j=%d failed\n", j);
      return 1;
    }
  }
  t_sync = NowMs();
  // 5. Resolve every stage before submitting anything: a failure here leaves
  //    no runs in flight, so seq (and the parity gate) stays consistent.
  Job job;
  job.direct_int4 = n->direct_active;
  job.bounded_bfp = bounded_bfp;
  job.ldc = N;
  job.rows = M;
  job.reduction = K;
  job.seq = seq;
  for (int rb = 0; rb < nb; ++rb) {
    Stage *ar = AStageFor(n, (K * 64 + rb) * 2 + par, K);
    for (int j = 0; j < slices; ++j) {
      Stage *ws = WeightSliceFor(n, n->pack_s, B, scales_f16, zeros_f16, K,
                                 block_size, j, wkey(j), /*pack=*/false);
      Stage *cs = CStageFor(n, (shape_id * 64 + rb * slices + j) * 2 + par);
      if (!ws || !cs) {
        NPU_DBG("npu dbg: stage null rb=%d j=%d\n", rb, j);
        return 1;
      }
      job.decodes.emplace_back(
          cs,
          static_cast<void *>(hOut + static_cast<std::size_t>(rb) * kRows * N +
                              j * kSliceCols));
    }
  }
  // 6. Submit the runs (no wait) and hand the job to the worker. The main
  //    stream gates on flag_dev: the worker sets it, stream-ordered on
  //    decode_s after the decodes, so every later graph op sees the NPU
  //    columns in `out` without the host ever blocking on run.wait.
  //    xrt::kernel::operator() throws when the run pool is exhausted; the
  //    already-submitted runs must still be drained by the worker (their C
  //    stages are in flight) but their decodes are dropped: the caller's
  //    fallback GEMM owns `out` for this call.
  try {
    job.runs.reserve(static_cast<std::size_t>(nb) * slices);
    for (int rb = 0; rb < nb; ++rb) {
      Stage *ar = AStageFor(n, (K * 64 + rb) * 2 + par, K);
      for (int j = 0; j < slices; ++j) {
        Stage *ws = WeightSliceFor(n, n->pack_s, B, scales_f16, zeros_f16, K,
                                   block_size, j, wkey(j), /*pack=*/false);
        Stage *cs = CStageFor(n, (shape_id * 64 + rb * slices + j) * 2 + par);
        if (n->direct_active)
          job.runs.push_back((*n->direct_kern)(kOpcode, insts.bo, insts.words,
              ar->bo, ws->bo, cs->bo, n->direct_metadata.at(par * 16 + j).bo));
        else
          job.runs.push_back(
              (*n->kern)(kOpcode, insts.bo, insts.words, ar->bo, ws->bo, cs->bo));
      }
    }
  } catch (const std::exception &e) {
    // Persistent submit failures (page-in budget exhausted) also starve the
    // GPU allocator on unified-memory hosts, so stop retrying after 3.
    if (++n->submit_fails >= 3) {
      fprintf(stderr, "npu: repeated submit failures, NPU offload off\n");
      n->disabled = true;
    }
    fprintf(stderr, "npu: submit failed (%s), this call falls back\n",
            e.what());
    job.decodes.clear();
    {
      std::lock_guard<std::mutex> lk(n->q_mu);
      n->jobs.push_back(std::move(job));
    }
    n->q_cv.notify_one();
    n->seq = seq; // worker still releases the gate; keep parity/seq moving
    return 1;     // trailing columns written: caller redoes the full GEMM
  }
  n->submit_fails = 0;
  // Establish the output ordering before publishing decodes to the worker.
  // If the main-stream join fails, drain the NPU staging reads without
  // decoding into output that the caller is about to recompute on the GPU.
  const bool joined = hipStreamWaitValue32(static_cast<hipStream_t>(stream),
      n->flag_dev, seq, hipStreamWaitValueGte) == hipSuccess;
  if (!joined)
    job.decodes.clear();
  {
    std::lock_guard<std::mutex> lk(n->q_mu);
    n->jobs.push_back(std::move(job));
  }
  n->q_cv.notify_one();
  n->seq = seq;
  if (!joined)
    return 1;
  NPU_DBG("npu dbg: timing M=%d nb=%d total=%.1f gate=%.1f pack_wait=%.1f "
          "sync=%.1f submit=%.1f\n",
          M, nb, NowMs() - t0, t_gate - t0, t_pack - t_gate, t_sync - t_pack,
          NowMs() - t_sync);
  static bool first_ok = true;
  if (first_ok) {
    first_ok = false;
    fprintf(stderr, "npu: first split ok: M=%d N=%d K=%d slices=%d\n", M, N, K,
            slices);
  }
  return 0;
}

#else // !HIPDNN_EP_HAVE_XRT

extern "C" int hipdnn_ep_npu_enabled(void) { return 0; }

extern "C" int npu_matmul_split(void *, const void *, const void *,
                                const void *, const void *, void *, int, int,
                                int, int) {
  return -1;
}

#endif
