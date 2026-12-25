/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "MlirCustomOp.h"

// CRITICAL: morphizen.hpp must be included before other morphizen headers
#include "morphizen/env_config.hpp"
#include "morphizen/morphizen.hpp"
#include "morphizen/onnxruntime_api.hpp"
#include <glog/logging.h>

// Protobuf headers
#include "google/protobuf/util/json_util.h"
#include "metadata.pb.h"

// Component headers
#include "../../common/dynamic_batch.hpp"
#include "../../common/temp_path.hpp"
#include "../../level-1-pass/src/MlirCompiler.h"
#include "HipDevice.h"
#include "InferenceState.h"
#include "hip/Compiler/RocMlir/RocMlirArtifactTarget.h"
#include "hip/Support/DiskFileSystem.h"
#include "hip/env.h" // shared cross-platform env reader (single Win32 call)
#include "hip/init_config_abi.h"
#include "hip/native_artifacts.h"
#include "hip/timing.h"
#include "pool_domain_policy.h"

// HIPDNN_EP_PERF instrumentation dependencies
#ifdef HIPDNN_EP_LINK_HIP_HOST
#include <hip/hip_runtime_api.h>
#endif
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>
#include <vector>

// Environment parameters (global scope, before namespace)
DEF_ENV_PARAM(MORPHIZEN_DEBUG_MLIR_BACKEND, "0")

#define MY_LOG(n) LOG_IF(INFO, ENV_PARAM(MORPHIZEN_DEBUG_MLIR_BACKEND) >= n)

namespace mlir_compilation {

// Tensor marshaling state - holds tensors, shapes, and span
struct TensorData {
  std::vector<tensor_t> tensors;
  std::vector<std::vector<int64_t>> shapes; // Storage for shape arrays
  span_t span;
};

static size_t ort_element_size(ONNXTensorElementDataType dtype) {
  switch (dtype) {
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT:
    return 4;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_DOUBLE:
    return 8;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16:
    return 2;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_BFLOAT16:
    return 2;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT8:
    return 1;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8:
    return 1;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT16:
    return 2;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT16:
    return 2;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32:
    return 4;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT32:
    return 4;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64:
    return 8;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT64:
    return 8;
  case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
    return 1;
  default:
    return 4;
  }
}

static size_t onnx_elem_type_size(int elem_type) {
  switch (elem_type) {
  case 1:
    return 4; // FLOAT
  case 2:
    return 1; // UINT8
  case 3:
    return 1; // INT8
  case 5:
    return 2; // INT16
  case 6:
    return 4; // INT32
  case 7:
    return 8; // INT64
  case 9:
    return 1; // BOOL
  case 10:
    return 2; // FLOAT16
  case 11:
    return 8; // DOUBLE
  case 12:
    return 4; // UINT32
  case 13:
    return 8; // UINT64
  case 16:
    return 2; // BFLOAT16
  default:
    return 4;
  }
}

// Build a mapping from compiler/meta_def input index to ORT kernel context
// input index. ORT's fused node may reorder inputs relative to the meta_def
// order; the mapping is recorded in meta_def.input_argument_indice by
// MorphiZen's Compile phase.
static std::vector<int>
build_input_index_map(const morphizen::MetaDefProto &meta_def) {
  int n = meta_def.inputs_size();
  std::vector<int> map(n);
  for (int i = 0; i < n; ++i) {
    map[i] = (!meta_def.input_argument_indice().empty())
                 ? meta_def.input_argument_indice(i)
                 : i;
    MY_LOG(3) << "Input map: compiler[" << i << "] '" << meta_def.inputs(i)
              << "' -> ort[" << map[i] << "]";
  }
  return map;
}

// Marshal input tensors from ORT context.
// input_index_map maps from compiler input index (= DLL input index) to
// the ORT kernel context input index.
TensorData marshal_input_tensors(OrtKernelContext *context,
                                 const std::vector<int> &input_index_map) {
  Ort::KernelContext ctx(context);
  size_t num_inputs = input_index_map.size();

  MY_LOG(2) << "Marshaling " << num_inputs << " input tensors";

  TensorData data;
  data.tensors.resize(num_inputs);
  data.shapes.resize(num_inputs);

  for (size_t i = 0; i < num_inputs; ++i) {
    int ort_idx = input_index_map[i];
    auto input_tensor = ctx.GetInput(ort_idx);
    auto tensor_info = input_tensor.GetTensorTypeAndShapeInfo();
    data.shapes[i] = tensor_info.GetShape();

    data.tensors[i].data = const_cast<void *>(input_tensor.GetTensorRawData());
    data.tensors[i].shape = data.shapes[i].data();
    data.tensors[i].rank = data.shapes[i].size();
    data.tensors[i].element_size =
        ort_element_size(tensor_info.GetElementType());
    // Carry the OrtValue's OrtMemoryInfoDeviceType straight into
    // tensor_t.memory_type (the enum values are 1:1, see custom_op_mlir.hpp).
    // prepare_input fast-paths TENSOR_MEMORY_GPU into an alias (no H2D copy);
    // CPU / FPGA / NPU fall through to the legacy host H2D path.
    data.tensors[i].memory_type =
        static_cast<int>(input_tensor.GetTensorMemoryInfo().GetDeviceType());

    MY_LOG(3) << "Input[" << i << "] (ort_idx=" << ort_idx
              << "): rank=" << data.tensors[i].rank
              << " element_size=" << data.tensors[i].element_size
              << " memory_type=" << data.tensors[i].memory_type;
  }

  data.span.data = data.tensors.data();
  data.span.count = data.tensors.size();

  return data;
}

// Build a mapping from metadata output index to ORT kernel context output
// index. The metadata output order (which matches the compiled DLL's output
// order) may differ from the meta_def output order (which matches the fused
// node / ORT kernel context order). MorphiZen's try_fuse() computes outputs
// via calculate_return_values() in DFS-topological order rather than
// preserving the caller-supplied output order. We resolve this by matching
// output names between the two orderings.
static std::vector<int> build_output_index_map(
    const google::protobuf::RepeatedPtrField<mlir_metadata::Output> &outputs,
    const morphizen::MetaDefProto &meta_def) {
  std::vector<int> map(outputs.size());
  for (int i = 0; i < outputs.size(); ++i) {
    const auto &name = outputs[i].name();
    int meta_def_idx = -1;
    for (int j = 0; j < meta_def.outputs_size(); ++j) {
      if (meta_def.outputs(j) == name) {
        meta_def_idx = j;
        break;
      }
    }
    CHECK(meta_def_idx >= 0)
        << "metadata output '" << name << "' not found in meta_def outputs";
    int ort_idx = (!meta_def.output_argument_indice().empty())
                      ? meta_def.output_argument_indice(meta_def_idx)
                      : meta_def_idx;
    map[i] = ort_idx;
    MY_LOG(3) << "Output map: metadata[" << i << "] '" << name
              << "' -> meta_def[" << meta_def_idx << "] -> ort[" << ort_idx
              << "]";
  }
  return map;
}

namespace {

// Parse metadata from JSON string in MetaDefProto
// Logs FATAL and terminates on failure
mlir_metadata::Metadata parse_metadata_from_metadef(
    const std::shared_ptr<const morphizen::PassContext> &context,
    const std::shared_ptr<morphizen::MetaDefProto> &meta_def) {

  auto metadata_json = context->get_meta_def_param(*meta_def);
  mlir_metadata::Metadata metadata;
  auto status =
      google::protobuf::util::JsonStringToMessage(metadata_json, &metadata);

  if (!status.ok()) {
    LOG(FATAL) << "Failed to parse MLIR metadata: " << status.ToString();
  }

  MY_LOG(1) << "Parsed metadata - Artifact filename: "
            << metadata.artifact_filename();
  return metadata;
}

// Load artifact bytes from EPContext file stream
// Logs FATAL and terminates on failure
std::vector<uint8_t> load_artifact_from_epcontext(
    const std::shared_ptr<const morphizen::PassContext> &context,
    const std::string &artifact_filename) {

  auto artifact_stream = context->open_file_for_read(artifact_filename);
  if (!artifact_stream) {
    LOG(FATAL) << "Failed to open artifact from EPContext: "
               << artifact_filename;
  }

  std::vector<uint8_t> artifact_bytes;
  artifact_bytes.reserve(1024 * 1024); // Start with 1MB

  const size_t chunk_size = 64 * 1024; // 64KB chunks
  uint8_t buffer[chunk_size];
  size_t total_read = 0;

  while (true) {
    size_t bytes_read = artifact_stream->fread(buffer, chunk_size);
    if (bytes_read == 0) {
      break;
    }
    artifact_bytes.insert(artifact_bytes.end(), buffer, buffer + bytes_read);
    total_read += bytes_read;

    if (bytes_read < chunk_size) {
      break; // EOF reached
    }
  }

  if (artifact_bytes.empty()) {
    LOG(FATAL) << "Failed to read artifact bytes from EPContext";
  }

  MY_LOG(1) << "Loaded artifact: " << total_read << " bytes";
  return artifact_bytes;
}

// Decide which loader the EP should use for this artifact. The format is
// recorded in the EPContext metadata by the compiler (artifact_format), which
// always sets it (see pass_main.cpp); an empty/unknown value means a malformed
// or pre-PR EPContext and is fatal here rather than mis-loaded.
customop::ArtifactKind determine_artifact_kind(const std::string &format_str) {
  customop::ArtifactKind kind;
  if (!customop::artifactKindFromFormat(format_str, kind)) {
    LOG(FATAL) << "EPContext metadata has empty/unknown artifact_format='"
               << format_str << "'; expected '"
               << customop::kArtifactFormatLlvmIr << "' or '"
               << customop::kArtifactFormatNative << "'.";
  }

#if !HIPDNN_EP_ENABLE_NATIVE_ARTIFACTS
  if (kind == customop::ArtifactKind::NATIVE) {
    throw std::runtime_error(hipdnn::kNativeArtifactsDisabledMessage);
  }
#endif

  MY_LOG(1) << "Artifact loader: "
            << (kind == customop::ArtifactKind::NATIVE ? "native (Plugin)"
                                                       : "LLVM IR (JIT)");
  return kind;
}

// The cache / EPContext identity is derived from the graph only, so a cached
// artifact is reused regardless of GPU or the rocMLIR switch. One that embeds
// rocMLIR code objects for another chip would load and then fail at the first
// dispatch, and one built with the opposite rocmlir / HIPDNN_EP_ROCMLIR or
// rocmlir_autotune / HIPDNN_EP_ROCMLIR_AUTOTUNE setting silently ignores the
// switch. Refuse all of them instead of running a stale artifact. The current
// target is resolved from this session's provider options, as the level-1
// pass did when it recorded the artifact's.
void check_rocmlir_arch(const morphizen::PassContext &context,
                        const std::string &recorded) {
  const std::string current = hip::compiler::rocMlirArtifactTarget(
      hip::compiler::resolveRocMlirSettings(
          context.get_provider_option(hip::compiler::kRocMlirOption),
          context.get_provider_option(hip::compiler::kRocMlirAutotuneOption)));
  if (recorded == current)
    return;
  auto describe = [](const std::string &arch) {
    return arch.empty() ? std::string("rocMLIR off") : "rocMLIR for " + arch;
  };
  LOG(FATAL) << "Cached MLIR artifact was compiled with " << describe(recorded)
             << ", but this session requests " << describe(current)
             << " (provider options rocmlir / rocmlir_autotune, "
                "HIPDNN_EP_ROCMLIR / HIPDNN_EP_ROCMLIR_AUTOTUNE / "
                "HIPDNN_EP_ROCMLIR_SPLITK / HIPDNN_EP_DEMOTE_F64 / ROCK_ARCH / "
                "active GPU). Delete the model cache or EPContext model and "
                "recompile.";
}
} // anonymous namespace

// ============================================================================
// HIPDNN_EP_PERF: per-inference CPU + GPU timing for MlirCustomOp::Compute().
//
// When HIPDNN_EP_PERF is set to "1" (or higher) at process start, every
// Compute() call emits one [PERF] line to stderr and a [PERF SUMMARY] block
// on DLL unload.  The breakdown intentionally splits:
//
//   wall            = total CPU time spent inside Compute (incl. post-compute
//                     fence); closest analog to OGA's reported decode latency
//   marshal_in      = CPU time building input tensor_t span from ORT context
//   marshal_out     = CPU time building output tensor_t span from ORT context
//   compute_cpu     = CPU wall time across inference_state_->compute() (host
//                     dispatch + synchronous kernel launches)
//   gpu             = hipEvent-measured GPU time across the same compute()
//                     call on the EP stream
//   fence_residual  = CPU time blocked in hipDeviceSynchronize() issued AFTER
//                     compute() returns; non-zero means compute() returned
//                     with async GPU work still outstanding
//
// Interpretation grid for the decode gap vs llama.cpp Vulkan:
//   compute_cpu >> gpu       -> host dispatch / launch overhead dominates
//                               (per-kernel hipLaunchKernel cost, bitcode
//                               trampolines, or glue code in the JITted
//                               per-model module)
//   fence_residual >> 0      -> compute() is queueing async GPU work; the
//                               host returns early and we under-count GPU
//                               per call
//   gpu close to llama.cpp   -> kernels themselves are not the problem;
//                               the gap is in launch/dispatch / glue
//   gpu >> llama.cpp         -> kernels are the problem (GEMM, MatMulNBits,
//                               attention, etc.)
//
// Overhead when disabled: ~0 (single branch on a cached bool).
// Overhead when enabled:  small per-call cost dominated by the
//   hipDeviceSynchronize fence at the end of the timing block and the
//   per-Compute fprintf line. hipEventCreate/Destroy is now amortized
//   (events are session-scoped, lazy-allocated on first perf-enabled
//   Compute), and the events themselves are created with
//   hipEventDisableSystemFence so record() does not issue a system-scope
//   acquire/release fence -- both wasted work for events we only read
//   after the device-wide sync.
// ============================================================================
namespace {

bool perf_enabled() {
#ifndef HIPDNN_EP_LINK_HIP_HOST
  return false;
#else
  // Consistent with the runtime's hipdnn_ep_perf_enabled()
  // (lib/Runtime/debug_log.h) -- both now read env through the shared
  // hip/env.h helper. PERF is on for HIPDNN_EP_PERF OR a set
  // HIPDNN_EP_TRACE_FILE. The trace case is load-bearing: without it a
  // trace-only run leaves perf=false here, so the per-op flush below never
  // runs and the chrome trace gets no per-op spans even though the runtime's
  // OP_PROFILE scopes are collecting them.
  static const bool enabled =
      hipdnn_ep::env_enabled("HIPDNN_EP_PERF") ||
      !hipdnn_ep::env_string("HIPDNN_EP_TRACE_FILE").empty();
  return enabled;
#endif
}

struct PerfSample {
  double wall_ms;
  double marshal_in_ms;
  double marshal_out_ms;
  double compute_cpu_ms;
  double gpu_ms;
  double fence_residual_ms;
};

class PerfCollector {
public:
  void record(const PerfSample &s) {
    std::lock_guard<std::mutex> g(mu_);
    samples_.push_back(s);
    const size_t idx = samples_.size();
    std::fprintf(stderr,
                 "[PERF] #%zu wall=%.3f marshal_in=%.3f marshal_out=%.3f "
                 "compute_cpu=%.3f gpu=%.3f fence_residual=%.3f (ms)\n",
                 idx, s.wall_ms, s.marshal_in_ms, s.marshal_out_ms,
                 s.compute_cpu_ms, s.gpu_ms, s.fence_residual_ms);
    std::fflush(stderr);
  }

  void dump_summary() {
    std::lock_guard<std::mutex> g(mu_);
    if (samples_.empty()) {
      return;
    }
    std::fprintf(stderr, "[PERF SUMMARY] total_inferences=%zu\n",
                 samples_.size());
    print_stats("wall_ms", &PerfSample::wall_ms);
    print_stats("marshal_in_ms", &PerfSample::marshal_in_ms);
    print_stats("marshal_out_ms", &PerfSample::marshal_out_ms);
    print_stats("compute_cpu_ms", &PerfSample::compute_cpu_ms);
    print_stats("gpu_ms", &PerfSample::gpu_ms);
    print_stats("fence_residual_ms", &PerfSample::fence_residual_ms);
    std::fflush(stderr);
  }

private:
  // Called with mu_ held.
  void print_stats(const char *name, double PerfSample::*field) {
    std::vector<double> v;
    v.reserve(samples_.size());
    double sum = 0.0;
    for (const auto &s : samples_) {
      v.push_back(s.*field);
      sum += s.*field;
    }
    std::sort(v.begin(), v.end());
    const double min = v.front();
    const double max = v.back();
    const double median = v[v.size() / 2];
    // p99 index is clamped to back() for small sample counts.
    const size_t p99_idx = (v.size() * 99) / 100;
    const double p99 = v[p99_idx < v.size() ? p99_idx : v.size() - 1];
    const double mean = sum / static_cast<double>(v.size());
    std::fprintf(stderr,
                 "[PERF SUMMARY] %-18s  min=%.3f  mean=%.3f  median=%.3f  "
                 "p99=%.3f  max=%.3f\n",
                 name, min, mean, median, p99, max);
  }

  std::mutex mu_;
  std::vector<PerfSample> samples_;
};

// Declared at namespace scope *before* g_perf_printer so that construction
// order (declaration order within a TU) guarantees g_perf_printer is
// destroyed first at DLL unload, while g_perf_collector is still alive for
// its dump_summary() call.
PerfCollector g_perf_collector;

PerfCollector &perf_collector() { return g_perf_collector; }

#ifdef HIPDNN_EP_LINK_HIP_HOST
// Per-Compute() timer for HIPDNN_EP_PERF, keeping all the event handling and
// PerfSample assembly in one place. It times the GPU work with a
// session-lifetime hipEvent pair (owned by MlirCustomOp, created lazily here
// and released in its destructor) and the host phases with steady_clock.
//
// Usage: construct it after Compute() begins, call record_start() just before
// the inference dispatch and record_stop() just after it returns, fill in the
// host-phase fields on a PerfSample, then call finish() -- which fences the
// device, reads the GPU elapsed time, fills in wall/gpu/fence_residual, and
// records the sample. Only construct it when perf is enabled; the disabled
// path must do no allocation and no timing.
class EpPerfTimer {
public:
  using clock = std::chrono::steady_clock;

  static double ms(clock::time_point a, clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  }

  // start_slot / stop_slot are MlirCustomOp's mutable void* event handles.
  // They are created once (on the first perf-enabled Compute()) and reused;
  // t_enter is captured after creation so the one-time cost is excluded.
  EpPerfTimer(void *&start_slot, void *&stop_slot, hipStream_t stream)
      : stream_(stream) {
    if (!start_slot) {
      // hipEventDisableSystemFence: see op_profile.cpp
      // (op_profile_make_marker) for the canonical rationale and
      // guardrail. Safe here -- elapsed time is read only after the
      // hipDeviceSynchronize() in finish().
      hipEvent_t a = nullptr, b = nullptr;
      (void)hipEventCreateWithFlags(&a, hipEventDisableSystemFence);
      (void)hipEventCreateWithFlags(&b, hipEventDisableSystemFence);
      start_slot = static_cast<void *>(a);
      stop_slot = static_cast<void *>(b);
    }
    start_ = static_cast<hipEvent_t>(start_slot);
    stop_ = static_cast<hipEvent_t>(stop_slot);
    t_enter_ = clock::now();
  }

  clock::time_point t_enter() const { return t_enter_; }
  clock::time_point t_after_compute() const { return t_after_compute_; }

  // HIP error codes are intentionally discarded: a failure here only corrupts
  // diagnostic numbers, never the inference result (the (void) cast also
  // silences MSVC C4834 on the [[nodiscard]] return).
  void record_start() { (void)hipEventRecord(start_, stream_); }
  void record_stop() {
    t_after_compute_ = clock::now();
    (void)hipEventRecord(stop_, stream_);
  }

  // Closes the timing window: fences the device (the residual measures async
  // work still queued after the dispatch returned), reads GPU elapsed time,
  // fills the device-side fields on the caller-populated sample, and records
  // it. The caller must have set the marshal_*/compute_cpu fields first.
  void finish(PerfSample &s) {
    (void)hipDeviceSynchronize();
    const auto t_after_fence = clock::now();
    float gpu_ms = 0.0f;
    (void)hipEventSynchronize(stop_);
    (void)hipEventElapsedTime(&gpu_ms, start_, stop_);
    s.wall_ms = ms(t_enter_, t_after_fence);
    s.gpu_ms = static_cast<double>(gpu_ms);
    s.fence_residual_ms = ms(t_after_compute_, t_after_fence);
    perf_collector().record(s);
  }

private:
  hipStream_t stream_ = nullptr;
  hipEvent_t start_ = nullptr;
  hipEvent_t stop_ = nullptr;
  clock::time_point t_enter_;
  clock::time_point t_after_compute_;
};
#endif // HIPDNN_EP_LINK_HIP_HOST

// Dumps the summary at DLL unload.  See ordering note above.
struct PerfSummaryPrinter {
  ~PerfSummaryPrinter() {
    if (perf_enabled()) {
      g_perf_collector.dump_summary();
    }
  }
};
PerfSummaryPrinter g_perf_printer;

// ===========================================================================
// Output-allocator (2-arg inference_compute) plumbing.
//
// The DLL receives no pre-filled outputs span. Instead, main_graph calls
// hipdnn_ep_alloc_output(out_idx, shape, rank, elem_size) for each graph
// output once its runtime shape is known; the runtime forwards to
// the callback the EP installed. The callback maps out_idx -> ORT output, asks
// ORT for the buffer at the DLL's in-graph shape, and returns a pointer the DLL
// writes into:
//   * GPU (aliased) output -> ORT's GPU-accessible pointer (zero-copy).
//   * host (CPU) output    -> an EP-owned GPU scratch pointer; Compute()
//                             D2H-copies it into ORT's host buffer afterwards.
// ===========================================================================

// One deferred copy out of EP GPU scratch: a host (CPU) output, or the first
// rows of a padded dynamic-batch output.
struct PendingD2H {
  void *gpu_src;  // EP GPU scratch the DLL wrote into
  void *host_dst; // ORT output buffer
  size_t nbytes;
  bool to_device = false; // ORT buffer is GPU memory (device-to-device copy)
};

// Per-Compute() context passed to the C callback via output_allocator_t.self.
// Lives on compute_with_output_allocator's stack for the duration of the 2-arg
// inference_compute; the allocator is cleared on the RuntimeState before it
// goes out of scope so `self` can never dangle.
struct OutputAllocatorCtx {
  Ort::KernelContext *ctx = nullptr;
  const google::protobuf::RepeatedPtrField<mlir_metadata::Output> *outputs =
      nullptr;
  const std::vector<int> *output_index_map = nullptr;
  // Borrowed from the MlirCustomOp instance (grow-on-demand, reused across
  // Compute()): one GPU scratch buffer per output index for host outputs.
  std::vector<HostOutputScratch> *host_out_scratch = nullptr;
  std::vector<PendingD2H> pending_d2h; // filled during compute, consumed after
  // Output-completeness guard: which metadata outputs received an alloc call.
  std::vector<bool> allocated;
  // Dynamic batch padding: the model runs `padded_rows` rows, ORT gets the
  // first `rows` of each output through `pad_out_scratch` (0 = no padding).
  int64_t rows = 0;
  int64_t padded_rows = 0;
  const customop::InferenceState *state = nullptr;
  std::vector<StateDeviceScratch> *pad_out_scratch = nullptr;
  // First failure found inside the callback; thrown after the compute.
  std::string error;
};

#ifdef HIPDNN_EP_LINK_HIP_HOST
// Ensure scratch[idx] holds at least nbytes of device memory. Grows by
// hipFree + hipMalloc (never shrinks). Safe within a Compute(): each output
// index is allocated exactly once, so a grow here cannot invalidate a pointer
// the DLL is still about to write this pass (distinct indices = distinct
// buffers). LOG(FATAL) on failure -- never returns null.
static void *ensure_host_out_slot(std::vector<HostOutputScratch> &scratch,
                                  size_t idx, size_t nbytes) {
  if (idx >= scratch.size())
    scratch.resize(idx + 1);
  HostOutputScratch &slot = scratch[idx];
  if (slot.capacity < nbytes) {
    if (slot.ptr)
      (void)hipFree(slot.ptr);
    void *p = nullptr;
    hipError_t e = hipMalloc(&p, nbytes ? nbytes : 1);
    if (e != hipSuccess || !p)
      LOG(FATAL) << "hipMalloc(" << nbytes
                 << ") for output-allocator host scratch failed: "
                 << hipGetErrorString(e);
    slot.ptr = p;
    slot.capacity = nbytes;
  }
  return slot.ptr;
}

// Ensure scratch[idx] holds at least nbytes of device memory from `state`'s
// transient arena (hipdnn_ep_state_device_alloc/free). If the slot was
// previously allocated from another state or is too small, release it back to
// its owning state first. LOG(FATAL) on failure -- never returns null.
static void *ensure_state_scratch_slot(std::vector<StateDeviceScratch> &scratch,
                                       const customop::InferenceState &state,
                                       size_t idx, size_t nbytes) {
  if (idx >= scratch.size())
    scratch.resize(idx + 1);
  StateDeviceScratch &slot = scratch[idx];
  const size_t alloc_bytes = nbytes ? nbytes : 1;
  if (!slot.ptr || slot.owner != &state || slot.capacity < alloc_bytes) {
    if (slot.ptr) {
      (void)slot.owner->device_free(slot.ptr);
      slot.ptr = nullptr;
      slot.capacity = 0;
      slot.owner = nullptr;
    }
    void *p = nullptr;
    const auto e = static_cast<hipError_t>(state.device_alloc(&p, alloc_bytes));
    if (e != hipSuccess || !p)
      LOG(FATAL) << "hipdnn_ep_state_device_alloc(" << alloc_bytes
                 << ") for dynamic-batch padding scratch failed: "
                 << hipGetErrorString(e);
    slot.ptr = p;
    slot.capacity = alloc_bytes;
    slot.owner = &state;
  }
  return slot.ptr;
}
#endif // HIPDNN_EP_LINK_HIP_HOST

// Removes a temporary directory on scope exit, including if subsequent setup
// or compilation steps throw.
struct ScopedTempDir {
  std::filesystem::path path;

  explicit ScopedTempDir(std::filesystem::path p) : path(std::move(p)) {}
  ~ScopedTempDir() {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  }
  ScopedTempDir(const ScopedTempDir &) = delete;
  ScopedTempDir &operator=(const ScopedTempDir &) = delete;
};

// Session-local writable overlay over the loaded EPContext FileSystem.
// On-demand batch compilation writes new externalized constants into a
// temporary directory instead of mutating a read-only/mmap-backed archive,
// while reads check the overlay first and fall back to the archive.
class OverlayFileSystem : public morphizen::FileSystem {
public:
  OverlayFileSystem(morphizen::FileSystem *base_fs,
                    const std::filesystem::path &temp_dir)
      : base_fs_(base_fs), writable_fs_(temp_dir.string().c_str()) {}

  morphizen::FileReader *create_reader(const char *path) override {
    if (!path)
      return nullptr;
    if (auto *r = writable_fs_.create_reader(path))
      return r;
    if (!base_fs_)
      return nullptr;
    if (auto *r = base_fs_->create_reader(path)) {
      base_readers_.insert(r);
      return r;
    }
    return nullptr;
  }

  morphizen::FileWriter *create_writer(const char *path) override {
    if (!path)
      return nullptr;
    return writable_fs_.create_writer(path);
  }

  void destroy_reader(morphizen::FileReader *reader) override {
    if (!reader)
      return;
    if (base_readers_.erase(reader) > 0) {
      base_fs_->destroy_reader(reader);
      return;
    }
    writable_fs_.destroy_reader(reader);
  }

  void destroy_writer(morphizen::FileWriter *writer) override {
    writable_fs_.destroy_writer(writer);
  }

private:
  morphizen::FileSystem *base_fs_;
  mlir::hip::DiskFileSystem writable_fs_;
  std::unordered_set<morphizen::FileReader *> base_readers_;
};

// C callback installed on the RuntimeState (output_allocator_t.allocate).
// noexcept: invoked from C (the model.dll runtime); a C++ exception crossing
// that boundary is UB. Any failure aborts via LOG(FATAL) with a clear message
// rather than returning null (a null would be written by the DLL -> segfault
// with no diagnostic).
void *output_allocate_cb(void *self, int64_t out_idx, const int64_t *shape,
                         int64_t rank, int64_t elem_size) noexcept {
  auto *octx = static_cast<OutputAllocatorCtx *>(self);
  try {
    if (out_idx < 0 || out_idx >= static_cast<int64_t>(octx->outputs->size())) {
      LOG(FATAL) << "output allocator: out_idx " << out_idx << " out of range ("
                 << octx->outputs->size() << " outputs)";
    }
    // Use the DLL's in-graph shape verbatim -- the EP never reshapes an output
    // here. The shape is computed in-graph by hip.alloc_output from its
    // producer's operands; when a dynamic output dim is sized from a graph
    // input's `memref.dim`, the requested shape already equals that input
    // buffer's allocated extent. ORT's GetOutput then returns the pre-bound
    // (IO-bound) buffer rather than allocating a fresh one, so when an input
    // and output are bound to the same buffer that identity is preserved with
    // no EP-side override.
    std::vector<int64_t> out_shape(shape, shape + rank);

    int ort_idx = (*octx->output_index_map)[static_cast<int>(out_idx)];
#ifdef HIPDNN_EP_LINK_HIP_HOST
    if (octx->padded_rows > 0) {
      // A padded batch: the DLL writes all padded rows into EP scratch and
      // ORT gets the real rows, which come first.
      size_t padded_bytes = static_cast<size_t>(elem_size);
      for (int64_t d : out_shape)
        padded_bytes *= static_cast<size_t>(d);
      void *gpu =
          ensure_state_scratch_slot(*octx->pad_out_scratch, *octx->state,
                                    static_cast<size_t>(out_idx), padded_bytes);
      octx->allocated[static_cast<size_t>(out_idx)] = true;
      if (rank < 1 || shape[0] != octx->padded_rows) {
        // The batch axis did not reach this output, which the independence
        // analysis should have refused. A C callback cannot throw through the
        // generated code, so let the model finish into scratch and fail the
        // call afterwards (compute_with_output_allocator); the data is never
        // copied out.
        if (octx->error.empty())
          octx->error =
              "dynamic batch: output idx " + std::to_string(out_idx) +
              " has dim 0 = " + std::to_string(rank < 1 ? -1 : shape[0]) +
              ", expected the padded batch " +
              std::to_string(octx->padded_rows);
        return gpu;
      }
      out_shape[0] = octx->rows;
      auto out_tensor = octx->ctx->GetOutput(ort_idx, out_shape);
      octx->pending_d2h.push_back(
          {gpu, out_tensor.GetTensorMutableRawData(),
           padded_bytes / static_cast<size_t>(octx->padded_rows) *
               static_cast<size_t>(octx->rows),
           static_cast<int>(out_tensor.GetTensorMemoryInfo().GetDeviceType()) ==
               TENSOR_MEMORY_GPU});
      return gpu;
    }
#endif
    auto out_tensor = octx->ctx->GetOutput(ort_idx, out_shape);
    int mem_type =
        static_cast<int>(out_tensor.GetTensorMemoryInfo().GetDeviceType());
    void *ort_ptr = out_tensor.GetTensorMutableRawData();

    octx->allocated[static_cast<size_t>(out_idx)] = true;

    if (mem_type == TENSOR_MEMORY_GPU) {
      // Zero-copy: ORT buffer is already GPU-accessible (e.g. the EP's
      // host-mapped allocator, or caller-provided device memory). The DLL
      // writes into it directly.
      return ort_ptr;
    }

    // Host (CPU) output: the DLL writes into EP GPU scratch; Compute()
    // D2H-copies into ort_ptr after inference_compute returns (the 2-arg
    // interface already stream-synced).
#ifdef HIPDNN_EP_LINK_HIP_HOST
    size_t nelem = 1;
    for (int64_t d : out_shape)
      nelem *= static_cast<size_t>(d);
    size_t nbytes = nelem * static_cast<size_t>(elem_size);
    void *gpu = ensure_host_out_slot(*octx->host_out_scratch,
                                     static_cast<size_t>(out_idx), nbytes);
    octx->pending_d2h.push_back({gpu, ort_ptr, nbytes});
    return gpu;
#else
    // Mock runtime writes host memory directly; no GPU staging needed.
    (void)elem_size;
    return ort_ptr;
#endif
  } catch (const std::exception &e) {
    LOG(FATAL) << "output allocator callback failed for out_idx " << out_idx
               << ": " << e.what();
  } catch (...) {
    LOG(FATAL) << "output allocator callback failed for out_idx " << out_idx
               << " (unknown exception)";
  }
  return nullptr; // unreachable: LOG(FATAL) aborts. Silences -Wreturn-type.
}

} // anonymous namespace

MlirCustomOp::MlirCustomOp(
    std::shared_ptr<const morphizen::PassContext> context,
    const std::shared_ptr<morphizen::MetaDefProto> &meta_def,
    onnxruntime::Model *model)
    : morphizen::CustomOpImp(context, meta_def, model) {

  MY_LOG(1) << "MlirCustomOp constructor";

  // Parse metadata from JSON
  metadata_ = parse_metadata_from_metadef(context, meta_def);
  check_rocmlir_arch(*context, metadata_.rocmlir_arch());
  const bool resolutionDisabled =
      context->get_provider_option("resolve_pool_domain_conflicts") == "0";
  if (!matchesPoolDomainPolicy(metadata_, resolutionDisabled))
    throw std::runtime_error(
        "Cached MLIR artifact has a missing or mismatched "
        "resolve_pool_domain_conflicts setting. Recompile the model cache "
        "or EPContext with matching options.");
  // Precompute index mappings (compiler order -> ORT kernel context order)
  input_index_map_ = build_input_index_map(*meta_def);
  output_index_map_ = build_output_index_map(metadata_.outputs(), *meta_def);
  artifact_kind_ = determine_artifact_kind(metadata_.artifact_format());
  auto artifact_bytes =
      load_artifact_from_epcontext(context, metadata_.artifact_filename());
  customop::useSelectedHipDevice();
  inference_state_ = load_state(artifact_bytes);

  // Dynamic batch: the artifacts compiled for one batch each.
  if (!metadata_.source_bytecode().empty() ||
      !metadata_.specializations().empty()) {
    if (!metadata_.source_bytecode().empty()) {
      // Keep the archive open after session creation so on-demand batch
      // compiles can read source_bytecode even under non-embed EPContext
      // creation (PassContextImp::on_custom_op_create_end otherwise resets
      // tar_file_).
      const_cast<morphizen::PassContext *>(context_.get())
          ->disable_delete_tar_file_in_session_created();
    }
    for (int i = 0; i < meta_def->inputs_size(); ++i)
      for (const auto &input : metadata_.inputs())
        if (input.name() == meta_def->inputs(i) && input.shape_size() > 0 &&
            input.shape(0) == -1)
          batch_inputs_.push_back(
              {i, input.name(), {input.shape().begin(), input.shape().end()}});
    for (const auto &spec : metadata_.specializations()) {
      std::string error;
      Specialization &slot = specializations_[spec.batch()];
      slot.bucket = true;
      slot.state = load_state(
          load_artifact_from_epcontext(context, spec.artifact_filename()),
          &error);
      if (!slot.state)
        LOG(WARNING) << "dynamic batch: bucket " << spec.batch()
                     << " could not be loaded and runs the generic artifact "
                        "or another bucket: "
                     << error;
    }
    MY_LOG(1) << "dynamic batch: " << specializations_.size() << " buckets, "
              << batch_inputs_.size() << " batch inputs, "
              << (metadata_.batch_independent() ? "padding allowed"
                                                : "no padding");
  }
  warn_if_buckets_differ_from_options();
}

// An EPContext model carries the buckets it was built with, whatever this
// session asks for: a session that sets max_dynamic_batch / compile_batches
// and loads a model built with other buckets would otherwise serve its
// batches differently without a word. (ORT's compatibility-info hook cannot
// report it: MorphiZen's validation only asks backend plugins, and this
// backend has none.)
void MlirCustomOp::warn_if_buckets_differ_from_options() const {
  const auto request = mlir_compiler_utils::readDynamicBatchRequest(
      [&](const char *option, const char *env) {
        auto value = context_->get_provider_option(option);
        return value ? *value : hipdnn_ep::env_string(env);
      });
  if (request.buckets.empty())
    return;
  std::string compiled, wanted;
  for (const auto &[batch, spec] : specializations_)
    if (spec.bucket)
      compiled += (compiled.empty() ? "" : ",") + std::to_string(batch);
  for (size_t batch : request.buckets)
    wanted += (wanted.empty() ? "" : ",") + std::to_string(batch);
  if (wanted == compiled)
    return;
  if (compiled.empty()) {
    // Skip the warning when the model does not qualify in this session (e.g.
    // rocMLIR off, static shapes, or another dynamic dim), where buckets were
    // legitimately not built.
    const bool rocmlir_enabled =
        hip::compiler::resolveRocMlirSettings(
            context_->get_provider_option(hip::compiler::kRocMlirOption),
            context_->get_provider_option(
                hip::compiler::kRocMlirAutotuneOption))
            .enabled;
    std::vector<mlir_compiler_utils::InputShape> shapes;
    shapes.reserve(metadata_.inputs_size());
    for (const auto &input : metadata_.inputs()) {
      mlir_compiler_utils::InputShape in;
      in.name = input.name();
      in.known = input.rank() >= 0;
      if (in.known)
        in.dims.assign(input.shape().begin(), input.shape().end());
      shapes.push_back(std::move(in));
    }
    if (!mlir_compiler_utils::dynamicBatchRefusal(rocmlir_enabled, shapes)
             .empty())
      return;
    LOG(WARNING) << "dynamic batch: this session asks for buckets " << wanted
                 << " but the compiled model holds none; running the generic "
                    "artifact";
    return;
  }
  LOG(WARNING) << "dynamic batch: this session asks for buckets " << wanted
               << " but the compiled model holds " << compiled
               << "; the model's buckets are used";
}

std::unique_ptr<customop::InferenceState>
MlirCustomOp::load_state(const std::vector<uint8_t> &artifact_bytes,
                         std::string *error,
                         morphizen::FileSystem *fs_override) const {
  // Get FileSystem from PassContext for constants file resolution unless a
  // caller-provided overlay FileSystem is supplied.
  // const_cast follows the established morphizen pattern (custom_op_imp.hpp).
  std::unique_ptr<morphizen::FileSystem> context_fs;
  morphizen::FileSystem *fs = fs_override;
  if (!fs) {
    context_fs =
        const_cast<morphizen::PassContext *>(context_.get())->get_file_system();
    fs = context_fs.get();
  }
  // The config borrows `options`, so it must outlive the create() call below.
  using ProviderOptionMap = std::map<std::string, std::string>;
  auto options = context_->get_all_provider_options();
  hipdnn_ep_init_config config{
      &options,
      [](void *self) -> size_t {
        return static_cast<const ProviderOptionMap *>(self)->size();
      },
      [](void *self, size_t index, const char **key, const char **value) {
        if (!key || !value)
          return;
        const auto &opts = *static_cast<const ProviderOptionMap *>(self);
        if (index >= opts.size()) {
          *key = nullptr;
          *value = nullptr;
          return;
        }
        auto it = std::next(opts.begin(), static_cast<ptrdiff_t>(index));
        *key = it->first.c_str();
        *value = it->second.c_str();
      }};
  return customop::InferenceState::create(artifact_bytes, fs, &config,
                                          artifact_kind_, error);
}

MlirCustomOp::~MlirCustomOp() {
#ifdef HIPDNN_EP_LINK_HIP_HOST
  // Free the host-output GPU scratch (one buffer per host output index) and
  // return the dynamic-batch padding scratch to its owning state's transient
  // arena before member destructors tear down any InferenceState.
  for (const HostOutputScratch &slot : host_out_scratch_)
    if (slot.ptr)
      (void)hipFree(slot.ptr);
  for (std::vector<StateDeviceScratch> *scratch :
       {&pad_in_scratch_, &pad_out_scratch_}) {
    for (StateDeviceScratch &slot : *scratch) {
      if (slot.ptr) {
        (void)slot.owner->device_free(slot.ptr);
        slot.ptr = nullptr;
        slot.capacity = 0;
        slot.owner = nullptr;
      }
    }
  }

  // Release the lazy-allocated HIPDNN_EP_PERF event pair. Created on first
  // perf-enabled Compute() and reused for the session lifetime; nullptr here
  // means perf was never enabled, so nothing to release. Guarded by
  // HIPDNN_EP_LINK_HIP_HOST (not BUILD_MOCK_RUNTIME): hipEvent_t /
  // hipEventDestroy are only declared when the HIP headers are linked, and
  // ep_perf_ev_* are only ever assigned by EpPerfTimer, which is itself behind
  // this same macro -- so in builds without it these handles are always null
  // and need no cleanup.
  if (ep_perf_ev_start_) {
    (void)hipEventDestroy(static_cast<hipEvent_t>(ep_perf_ev_start_));
    ep_perf_ev_start_ = nullptr;
  }
  if (ep_perf_ev_stop_) {
    (void)hipEventDestroy(static_cast<hipEvent_t>(ep_perf_ev_stop_));
    ep_perf_ev_stop_ = nullptr;
  }
#endif
}

// Output-allocator dispatch: 2-arg inference_compute with in-graph
// hip.alloc_output. The EP installs a per-Compute callback that hands each
// graph output an ORT (or GPU-scratch) buffer; host outputs are D2H-copied
// afterwards. See the OutputAllocatorCtx / output_allocate_cb block above.
void MlirCustomOp::compute_with_output_allocator(
    OrtKernelContext *context, const customop::InferenceState &state,
    int64_t batch, int64_t padded) const {
  MY_LOG(2) << "MlirCustomOp::compute_with_output_allocator()";

#ifdef HIPDNN_EP_LINK_HIP_HOST
  // This dispatch emits its own PerfSample (§4 per-call distribution) and
  // per-op flush (§3 GPU table) here, so under HIPDNN_EP_PERF=1 a session
  // produces EP-side [PERF]/[PERF SUMMARY] lines. There is no marshal-out
  // pre-pass (outputs are allocated in-graph via output_allocate_cb), so
  // marshal_out_ms is 0.
  const bool perf = perf_enabled();
  std::optional<EpPerfTimer> timer;
  EpPerfTimer::clock::time_point t_after_in{};
  if (perf)
    timer.emplace(ep_perf_ev_start_, ep_perf_ev_stop_,
                  static_cast<hipStream_t>(state.get_stream_raw()));
#endif

  auto inputs = marshal_input_tensors(context, input_index_map_);
#ifdef HIPDNN_EP_LINK_HIP_HOST
  // A padded batch: each batch input runs from device scratch holding its
  // rows followed by zero rows. The 2-arg compute is synchronous, so the
  // scratch is free again by the next call.
  if (padded > 0) {
    for (size_t k = 0; k < batch_inputs_.size(); ++k) {
      const size_t idx = static_cast<size_t>(batch_inputs_[k].index);
      tensor_t &t = inputs.tensors[idx];
      std::vector<int64_t> &shape = inputs.shapes[idx];
      size_t row = t.element_size;
      for (size_t d = 1; d < shape.size(); ++d)
        row *= static_cast<size_t>(shape[d]);
      const size_t real = row * static_cast<size_t>(batch);
      const size_t total = row * static_cast<size_t>(padded);
      char *dst = static_cast<char *>(
          ensure_state_scratch_slot(pad_in_scratch_, state, k, total));
      hipError_t e =
          hipMemcpy(dst, t.data, real,
                    t.memory_type == TENSOR_MEMORY_GPU ? hipMemcpyDeviceToDevice
                                                       : hipMemcpyHostToDevice);
      if (e == hipSuccess)
        e = hipMemset(dst + real, 0, total - real);
      if (e != hipSuccess)
        throw std::runtime_error(std::string("dynamic batch: padding input ") +
                                 batch_inputs_[k].name +
                                 " failed: " + hipGetErrorString(e));
      t.data = dst;
      t.memory_type = TENSOR_MEMORY_GPU;
      shape[0] = padded;
    }
  }
#else
  (void)batch;
  (void)padded;
#endif
#ifdef HIPDNN_EP_LINK_HIP_HOST
  if (perf)
    t_after_in = EpPerfTimer::clock::now();
#endif

  Ort::KernelContext ort_ctx(context);
  OutputAllocatorCtx octx;
  octx.ctx = &ort_ctx;
  octx.outputs = &metadata_.outputs();
  octx.output_index_map = &output_index_map_;
  octx.host_out_scratch = &host_out_scratch_;
  octx.allocated.assign(metadata_.outputs().size(), false);
  if (padded > 0) {
    octx.rows = batch;
    octx.padded_rows = padded;
    octx.state = &state;
    octx.pad_out_scratch = &pad_out_scratch_;
  }

  output_allocator_t alloc;
  alloc.self = &octx;
  alloc.allocate = &output_allocate_cb;
  state.set_output_allocator(&alloc);

#ifdef HIPDNN_EP_LINK_HIP_HOST
  if (perf)
    timer->record_start();
#endif

  int ret = state.compute(&inputs.span);

#ifdef HIPDNN_EP_LINK_HIP_HOST
  if (perf)
    timer->record_stop();
#endif

  // Clear before octx leaves scope so a stale self pointer can never be used by
  // a later call (e.g. the next Compute() before it reinstalls its own ctx).
  state.set_output_allocator(nullptr);

  if (!octx.error.empty())
    throw std::runtime_error(octx.error);
  if (ret != 0) {
    // Do not copy or publish outputs after a runtime admission/kernel failure.
    // The EP Compute callback converts this exception to an OrtStatus.
    throw std::runtime_error(
        "inference_compute (allocator) failed with code: " +
        std::to_string(ret));
  }

  // Output-completeness guard. Every declared output must be produced in-graph
  // (each yields a hip.alloc_output -> callback). A missing one means a
  // passthrough / aliased output the DLL never allocates -- unsupported today.
  // Fail loudly rather than hand ORT an uninitialized buffer (which can
  // silently pass a CPU-vs-CPU comparison).
  for (size_t i = 0; i < octx.allocated.size(); ++i) {
    if (!octx.allocated[i]) {
      LOG(FATAL) << "output allocator: output '"
                 << metadata_.outputs()[static_cast<int>(i)].name() << "' (idx "
                 << i
                 << ") was never allocated by the model.dll. Passthrough / "
                    "aliased outputs are not supported yet.";
    }
  }

#ifdef HIPDNN_EP_LINK_HIP_HOST
  // Deferred host-output copies. The 2-arg interface already stream-synced, so
  // the GPU scratch holds final data; a blocking hipMemcpy is safe.
  for (const auto &p : octx.pending_d2h) {
    hipError_t e = hipMemcpy(p.host_dst, p.gpu_src, p.nbytes,
                             p.to_device ? hipMemcpyDeviceToDevice
                                         : hipMemcpyDeviceToHost);
    if (e != hipSuccess) {
      LOG(FATAL) << "output allocator: D2H copy of " << p.nbytes
                 << " bytes failed: " << hipGetErrorString(e);
    }
  }

  if (perf) {
    // finish() fences after the post-compute D2H copies, so wall_ms /
    // fence_residual_ms capture host-visible completion.
    PerfSample s;
    s.marshal_in_ms = EpPerfTimer::ms(timer->t_enter(), t_after_in);
    s.marshal_out_ms = 0.0; // outputs are allocated in-graph, not marshaled
    s.compute_cpu_ms = EpPerfTimer::ms(t_after_in, timer->t_after_compute());
    timer->finish(s);
    const double outer_start_us = std::chrono::duration<double, std::micro>(
                                      timer->t_enter().time_since_epoch())
                                      .count();
    state.add_cpu_profile("[outer] Compute", outer_start_us, s.wall_ms);
    // Resolve the per-op table AFTER the timing window closes (see the
    // flush_op_profile contract -- keeps the resolve cost out of wall_ms).
    state.flush_op_profile();
  }
#endif

  MY_LOG(2) << "compute_with_output_allocator completed";
}

void MlirCustomOp::Compute(const OrtApi *api, OrtKernelContext *context) const {
  MY_LOG(2) << "MlirCustomOp::Compute() called";
  std::lock_guard<std::mutex> lock(compute_mutex_);
  customop::useSelectedHipDevice();
  int64_t batch = 0;
  int64_t padded = 0;
  bool empty = false;
  const customop::InferenceState &state =
      select_state(context, batch, padded, empty);
  if (empty)
    return;

  // Tell the runtime that a new forward pass is starting so per-Compute()
  // caches (currently the GQA seqlens_k cache) are invalidated. No-op if
  // the per-model bitcode predates the begin_compute export -- but in that
  // case the cache must be disabled via HIPDNN_EP_GQA_CACHE_SEQLENS=0
  // (default-on), otherwise stale values would survive across forward
  // passes. The mismatch is detected at session creation and produces a
  // LOG(WARNING). The call is a single cached indirect dispatch, so
  // leaving it on the fast path costs ~1 ns.
  state.begin_compute();

  // Pass nullptr for "0" or an absent option too: the runtime must drain any
  // deferred copies before a non-mirrored compute can overwrite their rows.
  uintptr_t address = 0;
  const std::string kv_mirror_option =
      context_->get_run_option("hipdnn_ep.kv_mirror", "");
  if (!kv_mirror_option.empty()) {
    const char *first = kv_mirror_option.data();
    const char *last = first + kv_mirror_option.size();
    if (last - first >= 2 && first[0] == '0' &&
        (first[1] == 'x' || first[1] == 'X'))
      first += 2;
    const auto parsed = std::from_chars(first, last, address, 16);
    if (parsed.ec != std::errc{} || parsed.ptr != last || address % 8 != 0) {
      (void)state.kv_mirror_begin(nullptr);
      throw std::invalid_argument("Invalid hipdnn_ep.kv_mirror table address");
    }
  }
  const int mirroring =
      state.kv_mirror_begin(reinterpret_cast<const void *>(address));
  if (mirroring < 0)
    throw std::runtime_error("KV mirror: initialization or drain failed");

  // Does everything: input marshaling, in-graph output allocation via the
  // callback, post-compute host D2H, and (when HIPDNN_EP_PERF is set) its own
  // timing + per-op profile flush.
  try {
    compute_with_output_allocator(context, state, batch, padded);
    if (mirroring && state.kv_mirror_finish() != 0)
      throw std::runtime_error("KV mirror: a copy to the host buffer failed");
  } catch (...) {
    // Discard unflushed rows and drain even when final submission throws.
    if (mirroring)
      (void)state.kv_mirror_begin(nullptr);
    throw;
  }
  MY_LOG(2) << "Compute completed successfully";
}

const customop::InferenceState &
MlirCustomOp::select_state(OrtKernelContext *context, int64_t &batch,
                           int64_t &padded, bool &empty) const {
  if (batch_inputs_.empty())
    return *inference_state_;
  Ort::KernelContext ctx(context);
  std::vector<int64_t> dims;
  std::string listed; // "x=3, y=2", for the warning
  for (const BatchInput &input : batch_inputs_) {
    std::vector<int64_t> shape = ctx.GetInput(input_index_map_[input.index])
                                     .GetTensorTypeAndShapeInfo()
                                     .GetShape();
    dims.push_back(shape.empty() ? -1 : shape[0]);
    listed += (listed.empty() ? "" : ", ") + input.name + "=" +
              std::to_string(dims.back());
  }
  const int64_t b = dims[0];
  std::string generic; // why the generic artifact runs, when it does
  if (b < 0 || std::any_of(dims.begin(), dims.end(),
                           [&](int64_t d) { return d != b; })) {
    generic = "the batch inputs disagree on the batch (" + listed + ")";
  } else if (b == 0) {
    // Nothing to compute, and the generic runtime kernels reject an empty
    // buffer. When the outputs' shapes are known, the answer is empty outputs.
    if (write_empty_outputs(context)) {
      empty = true;
      return *inference_state_;
    }
    generic = "batch 0";
  } else {
    auto exact = specializations_.find(b);
    if (exact != specializations_.end() && exact->second.state)
      return *exact->second.state;
#ifdef HIPDNN_EP_LINK_HIP_HOST
    // The smallest bucket above b, when no op mixes samples.
    if (metadata_.batch_independent())
      for (auto it = specializations_.upper_bound(b);
           it != specializations_.end(); ++it)
        if (it->second.bucket && it->second.state) {
          batch = b;
          padded = it->first;
          return *it->second.state;
        }
#endif
    generic = "batch " + std::to_string(b);
    if (exact == specializations_.end()) {
      if (runtime_compiled_ >= kMaxRuntimeSpecializations)
        generic += " (the limit of " +
                   std::to_string(kMaxRuntimeSpecializations) +
                   " compiles at run time is reached)";
      else if (const customop::InferenceState *compiled = compile_batch(b))
        return *compiled;
    }
  }
  if (generic_warned_.insert(generic).second)
    LOG(WARNING) << "dynamic batch: " << generic
                 << ": running the artifact compiled for dynamic shapes, which "
                    "has no rocMLIR kernels and is much slower";
  return *inference_state_;
}

// Gives every output the empty tensor a batch of 0 produces. Possible when the
// ops keep samples apart (so every output's dim 0 is the batch, which
// isBatchIndependent checks) and the other dims of every output are static.
bool MlirCustomOp::write_empty_outputs(OrtKernelContext *context) const {
  if (!metadata_.batch_independent())
    return false;
  std::vector<std::vector<int64_t>> shapes;
  for (const auto &output : metadata_.outputs()) {
    std::vector<int64_t> shape(output.shape().begin(), output.shape().end());
    if (shape.empty() || shape[0] != -1 ||
        std::any_of(shape.begin() + 1, shape.end(),
                    [](int64_t d) { return d < 0; }))
      return false;
    shape[0] = 0;
    shapes.push_back(std::move(shape));
  }
  Ort::KernelContext ctx(context);
  for (size_t i = 0; i < shapes.size(); ++i)
    ctx.GetOutput(output_index_map_[i], shapes[i]);
  return true;
}

// Compile an exact specialization for `batch` from the kept bytecode, as the
// buckets were compiled at session creation, with the rocMLIR settings the
// buckets were built with (not this session's: an EPContext model can be
// loaded under other ones). Blocks this call (and, through compute_mutex_,
// every other call on the session) for the compile. Null when it cannot or
// fails, which is not retried for that batch: the caller runs the generic
// artifact, so a compile that fails (out of memory, a bad shape) does not take
// the session down.
const customop::InferenceState *
MlirCustomOp::compile_batch(int64_t batch) const {
  // No kept bytecode: the model holds ORT-memory initializers (see
  // compile_batch_specializations), or only the buckets were asked for.
  if (metadata_.source_bytecode().empty())
    return nullptr;
  Specialization &slot = specializations_[batch];
  const auto start = std::chrono::steady_clock::now();
  try {
    if (!context_->open_file_for_read(metadata_.source_bytecode())) {
      LOG(WARNING) << "dynamic batch: " << metadata_.source_bytecode()
                   << " is missing; cannot compile batch " << batch;
      return nullptr;
    }
    std::vector<uint8_t> source =
        load_artifact_from_epcontext(context_, metadata_.source_bytecode());
    hipdnn::level1pass::CompilationConfig config =
        hipdnn::level1pass::MlirCompiler::loadConfig(*context_);
    config.artifactFormat = artifact_kind_ == customop::ArtifactKind::NATIVE
                                ? hipdnn::level1pass::ArtifactFormat::NATIVE
                                : hipdnn::level1pass::ArtifactFormat::LLVM_IR;
    config.rocMlir.enabled = metadata_.specialization_rocmlir();
    config.rocMlir.autotune = metadata_.specialization_autotune();
    config.rocMlir.autotuneFromOption = true;
    for (const BatchInput &input : batch_inputs_)
      config.inputShapes.push_back(
          mlir_compiler_utils::inputShapeSpec(input.name, input.dims, batch));
    auto base_fs =
        const_cast<morphizen::PassContext *>(context_.get())->get_file_system();
    std::error_code ec;
    ScopedTempDir overlay_dir(
        mlir_compiler_utils::createPrivateTempDir("_dynbatch", ec));
    if (overlay_dir.path.empty() || ec) {
      LOG(WARNING) << "dynamic batch: failed to create scratch directory: "
                   << ec.message();
      return nullptr;
    }
    OverlayFileSystem overlay_fs(base_fs.get(), overlay_dir.path);
    auto artifact = hipdnn::level1pass::MlirCompiler::compileFromBytecode(
        std::string(source.begin(), source.end()), config, &overlay_fs);
    if (!artifact) {
      LOG(WARNING) << "dynamic batch: compiling batch " << batch << " failed";
      return nullptr;
    }
    std::string error;
    slot.state = load_state(artifact->bytes, &error, &overlay_fs);
    if (!slot.state) {
      LOG(WARNING) << "dynamic batch: batch " << batch
                   << " compiled but could not be loaded: " << error;
      return nullptr;
    }
  } catch (const std::exception &e) {
    LOG(WARNING) << "dynamic batch: compiling batch " << batch
                 << " failed: " << e.what();
    return nullptr;
  }
  ++runtime_compiled_;
  const double seconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
          .count();
  LOG(INFO) << "dynamic batch: compiled batch " << batch << " on first use in "
            << seconds << " s";
  TIMING_LOG("[dynamic-batch] compiled batch %lld: %.3fs\n",
             static_cast<long long>(batch), seconds);
  return slot.state.get();
}

} // namespace mlir_compilation
