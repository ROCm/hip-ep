/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#include "debug_log.h"
#include "hip_cleanup.h"
#include "hipdnn_ep_runtime.h"
#include "op_profile.h"
#include "runtime_state_internal.h"

#include <iterator>
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <new>
#include <unordered_map>
#include <vector>

// Fallback element size when tensor metadata is missing (covers fp32).
static constexpr size_t kDefaultElementSize = 4;
//===----------------------------------------------------------------------===//
// Per-Inference Performance Measurement (gated on HIPDNN_EP_PERF)
//===----------------------------------------------------------------------===//
// Records hipEvents on the GPU stream at phase boundaries to measure:
//   H2D  = time for all host-to-device async copies
//   Compute = time for main_graph GPU kernel dispatches
//   D2H  = time for all device-to-host async copies + stream sync
//
// Phase boundaries are derived from the calls the generated main_graph
// actually makes (see GenerateInterface.cpp), which under the output-allocator
// ABI is only prepare_input and stream_sync:
//   prepare_input(0)   -> H2D start
//   prepare_input(last) -> H2D end / compute start
//   finalize_output(first) -> compute end / D2H start, when the legacy
//                             host-output path runs at all
//   stream_sync()      -> D2H end, then log results
//
// Every span must have both of its events recorded before it is queried:
// hipEventElapsedTime on an unrecorded event returns
// hipErrorInvalidResourceHandle, and HIP holds that error in the last-error
// slot until something reads it -- which means the next custom kernel's
// post-launch hipGetLastError() reports it as its own launch failure. The
// *_recorded flags below make the "both events recorded" invariant explicit
// rather than implied by which callbacks happen to fire.
struct PerfState {
  hipEvent_t h2d_start = nullptr;
  hipEvent_t h2d_end = nullptr;
  hipEvent_t d2h_start = nullptr;
  hipEvent_t d2h_end = nullptr;
  size_t h2d_bytes = 0;
  size_t h2d_count = 0;
  size_t d2h_bytes = 0;
  size_t d2h_count = 0;
  unsigned inference_num = 0;
  bool initialized = false;
  bool h2d_end_recorded = false;
  bool d2h_start_recorded = false;
};
static PerfState g_perf;

static void perf_ensure_events() {
  if (g_perf.initialized)
    return;
  // hipEventDisableSystemFence: see op_profile.cpp
  // (op_profile_make_marker) for the canonical rationale and the
  // "never set without a following sync" guardrail. Safe here -- these phase
  // events are read via hipEventElapsedTime only after hipStreamSynchronize.
  if (hipEventCreateWithFlags(&g_perf.h2d_start, hipEventDisableSystemFence) !=
          hipSuccess ||
      hipEventCreateWithFlags(&g_perf.h2d_end, hipEventDisableSystemFence) !=
          hipSuccess ||
      hipEventCreateWithFlags(&g_perf.d2h_start, hipEventDisableSystemFence) !=
          hipSuccess ||
      hipEventCreateWithFlags(&g_perf.d2h_end, hipEventDisableSystemFence) !=
          hipSuccess) {
    fprintf(stderr,
            "[PERF] WARNING: hipEventCreateWithFlags failed, disabling PERF\n");
    if (g_perf.h2d_start) {
      (void)hipEventDestroy(g_perf.h2d_start);
      g_perf.h2d_start = nullptr;
    }
    if (g_perf.h2d_end) {
      (void)hipEventDestroy(g_perf.h2d_end);
      g_perf.h2d_end = nullptr;
    }
    if (g_perf.d2h_start) {
      (void)hipEventDestroy(g_perf.d2h_start);
      g_perf.d2h_start = nullptr;
    }
    if (g_perf.d2h_end) {
      (void)hipEventDestroy(g_perf.d2h_end);
      g_perf.d2h_end = nullptr;
    }
    return;
  }
  g_perf.initialized = true;
}

// Resolve the three phase spans of the inference that just drained.
//
// Both callers go through here because the HIP last-error slot must be left
// clean: an error stays there until it is read, so a failed event query would
// otherwise surface as a bogus "launch failed" from the next kernel that
// checks after its launch. Any error already pending on entry belongs to the
// inference that just ran, so it is reported here instead of being silently
// overwritten by the queries below.
static void perf_resolve_spans(float *h2d_ms, float *compute_ms,
                               float *d2h_ms) {
  hipError_t pending = hipGetLastError();
  if (pending != hipSuccess)
    fprintf(stderr,
            "[PERF] WARNING: HIP error pending at inference boundary: "
            "%s\n",
            hipGetErrorString(pending));

  struct Span {
    const char *name;
    hipEvent_t start;
    hipEvent_t end;
    float *out;
    bool *warned; // warn once per span: a broken span fails every inference
  };

  static bool warnedH2D = false, warnedCompute = false, warnedD2H = false;
  for (const Span &span :
       {Span{"H2D", g_perf.h2d_start, g_perf.h2d_end, h2d_ms, &warnedH2D},
        Span{"Compute", g_perf.h2d_end, g_perf.d2h_start, compute_ms,
             &warnedCompute},
        Span{"D2H", g_perf.d2h_start, g_perf.d2h_end, d2h_ms, &warnedD2H}}) {
    // hipEventElapsedTime leaves the output untouched on failure.
    *span.out = 0.0f;
    hipError_t err = hipEventElapsedTime(span.out, span.start, span.end);
    if (err == hipSuccess)
      continue;
    if (!*span.warned) {
      *span.warned = true;
      fprintf(stderr,
              "[PERF] WARNING: %s span unavailable (%s); it will read "
              "0.00 ms\n",
              span.name, hipGetErrorString(err));
    }
    (void)hipGetLastError();
  }
}

//===----------------------------------------------------------------------===//
// GPU Tensor Buffer Pool
//===----------------------------------------------------------------------===//
// Reuses GPU allocations across inferences to eliminate per-call
// hipMalloc/hipFree overhead. Safe because tensor shapes (and therefore sizes)
// are fixed across inferences for a given model.

static std::unordered_map<size_t, std::vector<void *>> g_gpu_buffer_pool;

static void *pool_alloc(size_t size_bytes) {
  assert(size_bytes > 0 && "pool_alloc: size_bytes must be positive");
  auto it = g_gpu_buffer_pool.find(size_bytes);
  if (it != g_gpu_buffer_pool.end() && !it->second.empty()) {
    void *ptr = it->second.back();
    it->second.pop_back();
    return ptr;
  }
  void *ptr = nullptr;
  if (hipMalloc(&ptr, size_bytes) != hipSuccess)
    return nullptr;
  return ptr;
}

static void pool_release(void *ptr, size_t size_bytes) {
  assert(size_bytes > 0 && "pool_release: size_bytes must be positive");
  if (ptr)
    g_gpu_buffer_pool[size_bytes].push_back(ptr);
}

// Element size is read from tensor_t.element_size (set by EP caller)

// Helper function to check and log gcnArchName
static void check_gcnarch(const char *location) {
  if (!hipdnn_ep_debug_enabled())
    return;
  hipDeviceProp_t prop;
  hipError_t err = hipGetDeviceProperties(&prop, 0);
  if (err == hipSuccess) {
    fprintf(stderr, "[%s] gcnArchName='%s' (len=%zu)\n", location,
            prop.gcnArchName, strlen(prop.gcnArchName));
  } else {
    fprintf(stderr, "[%s] ERROR: hipGetDeviceProperties failed: %d\n", location,
            err);
  }
}

// Helper: Calculate total size in bytes for a tensor.
//
// Return value semantics:
//   * size_bytes > 0  -- regular non-empty tensor.
//   * size_bytes == 0 -- legitimate zero-element tensor (any shape[i] == 0),
//                        OR genuinely invalid input (rank>0 with null shape,
//                        any shape[i] < 0, or overflow). Callers that need
//                        to distinguish must inspect shape themselves.
//
// Zero-sized dims are legal under the ONNX spec and are produced routinely
// in practice (e.g. KV-cache `past_key_values.*.key/value` with shape
// [B, H, 0, D] on the first prefill step when past_sequence_length==0;
// OGA VLM decode supplies image_features as [0, hidden_size] every step
// after the prompt has been processed). The prepare_input / prepare_output
// path treats size_bytes==0 as a successful empty pass-through; this helper
// therefore must return 0 silently for zero-sized dims rather than logging
// "Invalid dimension" to stderr, which (a) is misleading because the input
// is correct, and (b) used to spam once per zero-dim tensor per inference
// step on every VLM model.
//
// Strictly-negative dims still indicate corrupt metadata and remain a
// reported error.
static size_t calculateTensorSize(const int64_t *shape, size_t rank,
                                  size_t element_size) {
  if (rank == 0) {
    return element_size; // Rank-0 scalar: 1 element
  }
  if (!shape) {
    return 0;
  }

  // Reject strictly-negative dims (corrupt metadata). Zero is allowed.
  for (size_t i = 0; i < rank; i++) {
    if (shape[i] < 0) {
      fprintf(stderr, "Invalid dimension at index %zu: %lld\n", i,
              (long long)shape[i]);
      return 0;
    }
  }

  // Multiply with overflow check. Skip the division guard when the current
  // dim is zero -- a zero factor cannot overflow, and SIZE_MAX/0 would be
  // undefined behavior. Once total_elements hits zero it stays there, which
  // is the correct answer for any zero-element tensor regardless of the
  // remaining dims.
  size_t total_elements = 1;
  for (size_t i = 0; i < rank; i++) {
    size_t dim = static_cast<size_t>(shape[i]);
    if (dim != 0 && total_elements > SIZE_MAX / dim) {
      fprintf(stderr, "Tensor size overflow at dimension %zu\n", i);
      return 0;
    }
    total_elements *= dim;
  }

  if (total_elements > SIZE_MAX / element_size) {
    fprintf(stderr, "Tensor size overflow when applying element size\n");
    return 0;
  }

  return total_elements * element_size;
}

// Prepare input tensor: parse, validate, allocate GPU buffer, H2D transfer
int hipdnn_ep_tensor_prepare_input(RuntimeState *state, span_t *inputs,
                                   size_t index, size_t expected_rank,
                                   TensorBuffer *out_buffer) {
  check_gcnarch("BEFORE prepare_input");

  // VERIFICATION: Struct sizes
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] === Struct Size Verification ===\n");
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] sizeof(TensorBuffer) = %zu\n",
                    sizeof(TensorBuffer));
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] offsetof(TensorBuffer, gpu_ptr) = %zu\n",
                    offsetof(TensorBuffer, gpu_ptr));
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] offsetof(TensorBuffer, host_ptr) = %zu\n",
                    offsetof(TensorBuffer, host_ptr));
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] offsetof(TensorBuffer, shape_ptr) = %zu\n",
                    offsetof(TensorBuffer, shape_ptr));
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] offsetof(TensorBuffer, rank) = %zu\n",
                    offsetof(TensorBuffer, rank));
  RUNTIME_DEBUG_LOG(
      "[Runtime DEBUG] offsetof(TensorBuffer, size_bytes) = %zu\n",
      offsetof(TensorBuffer, size_bytes));
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] offsetof(TensorBuffer, is_pooled) = %zu\n",
                    offsetof(TensorBuffer, is_pooled));

  // VERIFICATION: tensor_t struct
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] sizeof(tensor_t) = %zu\n",
                    sizeof(tensor_t));
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] offsetof(tensor_t, data) = %zu\n",
                    offsetof(tensor_t, data));
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] offsetof(tensor_t, shape) = %zu\n",
                    offsetof(tensor_t, shape));
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] offsetof(tensor_t, rank) = %zu\n",
                    offsetof(tensor_t, rank));

  // Validate arguments
  if (!state) {
    fprintf(stderr, "hipdnn_ep_tensor_prepare_input: null state\n");
    return HIPDNN_EP_ERR_NULL_POINTER;
  }
  if (!inputs) {
    fprintf(stderr, "hipdnn_ep_tensor_prepare_input: null inputs\n");
    return HIPDNN_EP_ERR_NULL_POINTER;
  }
  if (!out_buffer) {
    fprintf(stderr, "hipdnn_ep_tensor_prepare_input: null out_buffer\n");
    return HIPDNN_EP_ERR_NULL_POINTER;
  }

  // VERIFICATION: span_t access
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] inputs pointer = %p\n", (void *)inputs);
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] inputs->data = %p\n",
                    (void *)inputs->data);
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] inputs->count = %zu\n", inputs->count);

  // Validate index bounds
  if (index >= inputs->count) {
    fprintf(
        stderr,
        "hipdnn_ep_tensor_prepare_input: index %zu out of bounds (count=%zu)\n",
        index, inputs->count);
    return HIPDNN_EP_ERR_INDEX_OUT_OF_BOUNDS;
  }

  // Extract tensor from span
  tensor_t *tensor = &inputs->data[index];

  // DUMP: Raw memory of tensor_t struct
  RUNTIME_DEBUG_LOG(
      "[Runtime DEBUG] tensor_t struct memory dump (address=%p):\n",
      (void *)tensor);
  auto *bytes = reinterpret_cast<unsigned char *>(tensor);
  for (size_t i = 0; i < sizeof(tensor_t); i++) {
    RUNTIME_DEBUG_LOG("  [%02zu] = 0x%02x\n", i, bytes[i]);
  }

  // DUMP: Field values
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] tensor->data = %p\n", tensor->data);
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] tensor->shape = %p\n",
                    (void *)tensor->shape);
  RUNTIME_DEBUG_LOG("[Runtime DEBUG] tensor->rank = %zu\n", tensor->rank);

  // Validate field access doesn't corrupt memory (re-read test)
  void *data_before = tensor->data;
  int64_t *shape_before = tensor->shape;
  size_t rank_before = tensor->rank;

  // Re-read and compare
  if (tensor->data != data_before || tensor->shape != shape_before ||
      tensor->rank != rank_before) {
    fprintf(stderr, "[Runtime ERROR] Struct fields changed on re-read!\n");
    fprintf(stderr, "  data: %p -> %p\n", data_before, tensor->data);
    fprintf(stderr, "  shape: %p -> %p\n", (void *)shape_before,
            (void *)tensor->shape);
    fprintf(stderr, "  rank: %zu -> %zu\n", rank_before, tensor->rank);
    return HIPDNN_EP_ERR_NULL_POINTER; // Use generic error code
  }

  // Shape must be present (or rank==0 for scalars).
  if (!tensor->shape && tensor->rank != 0) {
    fprintf(stderr,
            "hipdnn_ep_tensor_prepare_input: tensor[%zu].shape is null\n",
            index);
    return HIPDNN_EP_ERR_NULL_POINTER;
  }

  // Validate rank
  if (tensor->rank != expected_rank) {
    fprintf(stderr,
            "hipdnn_ep_tensor_prepare_input: rank mismatch at index %zu "
            "(expected %zu, got %zu)\n",
            index, expected_rank, tensor->rank);
    return HIPDNN_EP_ERR_RANK_MISMATCH;
  }

  // Read element size from tensor struct (set by EP caller)
  size_t element_size = tensor->element_size;
  if (element_size == 0) {
    fprintf(stderr,
            "hipdnn_ep_tensor_prepare_input: tensor[%zu].element_size is 0, "
            "defaulting to %zu\n",
            index, kDefaultElementSize);
    element_size = kDefaultElementSize;
  }

  // Calculate buffer size
  size_t size_bytes =
      calculateTensorSize(tensor->shape, tensor->rank, element_size);

  // Empty tensors (any dim == 0 -> size_bytes == 0) are legitimate inputs --
  // e.g. KV cache `past_key_values.*.key/value` with shape [B, H, 0, D] on
  // the prefill step (past_sequence_length == 0).  ORT supplies these with
  // `data == nullptr` because there is nothing to copy; we must accept that
  // and let downstream compiled kernels see an empty dim and iterate zero
  // times.  Skip the null-data check, skip pool_alloc + H2D, and return
  // SUCCESS with a zero-size buffer (gpu_ptr=nullptr is fine because
  // compiled MLIR kernels never dereference it when the corresponding dim
  // is zero).
  if (size_bytes == 0) {
    out_buffer->gpu_ptr = nullptr;
    out_buffer->host_ptr = tensor->data;
    out_buffer->shape_ptr = tensor->shape;
    out_buffer->rank = tensor->rank;
    out_buffer->size_bytes = 0;
    out_buffer->is_pooled = false;
    out_buffer->is_aliased = false;
    return HIPDNN_EP_SUCCESS;
  }

  // Non-empty: data must be non-null now.
  if (!tensor->data) {
    fprintf(stderr,
            "hipdnn_ep_tensor_prepare_input: tensor[%zu].data is null but "
            "size_bytes=%zu (rank=%zu)\n",
            index, size_bytes, tensor->rank);
    return HIPDNN_EP_ERR_NULL_POINTER;
  }

  RUNTIME_DEBUG_LOG(
      "[Runtime DEBUG] prepare_input[%zu]: rank=%zu element_size=%zu "
      "size_bytes=%zu memory_type=%d\n",
      index, tensor->rank, element_size, size_bytes, tensor->memory_type);

  // Fast path: caller already placed `data` in GPU-accessible memory
  // (TENSOR_MEMORY_GPU), so we alias the buffer instead of pool_alloc + H2D.
  // This is the path that eliminates the per-decode 2 GB KV-cache H2D copy
  // when OGA's MorphiZenEP device interface allocated KV cache via our
  // hipHostMalloc(Mapped|Coherent) allocator (path A). The caller still owns
  // the buffer; finalize_output / free_input must skip pool_release in
  // this case (gated by TensorBuffer.is_aliased).
  //
  // Other memory_type values (CPU / FPGA / NPU) fall through to the legacy
  // host H2D path below — preserves behaviour for hip-test,
  // hip-onnx-runner, and the OGA path-B-only configuration where KV cache
  // still lives in host RAM.
  const bool alias_caller_buffer = (tensor->memory_type == TENSOR_MEMORY_GPU);
  void *gpu_ptr = nullptr;
  if (alias_caller_buffer) {
    gpu_ptr = tensor->data;
  } else {
    // Allocate GPU buffer (pool reuses across inferences)
    gpu_ptr = pool_alloc(size_bytes);
    if (!gpu_ptr) {
      fprintf(stderr,
              "hipdnn_ep_tensor_prepare_input: failed to allocate %zu bytes\n",
              size_bytes);
      return HIPDNN_EP_ERR_GPU_ALLOC_FAILED;
    }
  }

  // PERF: at the start of each new inference, flush the previous inference's
  // timing breakdown (one line, easy to grep) and open a new window. We
  // piggy-back on prepare_input(0) instead of using a dedicated sync hook
  // because main_graph IR doesn't emit one.
  //
  // PERF mode trade-off (intentional, not a bug): the hipStreamSynchronize
  // below is *required* to make hipEventElapsedTime return valid per-phase
  // numbers (the H2D / Compute / D2H events are async-recorded on the GPU
  // stream and only become measurable once the stream has drained). The
  // cost is that each inference's stream is forced to fully serialise
  // before the next inference can submit work, which kills the natural
  // pipeline overlap between consecutive inferences and *artificially
  // lowers the measured TPS* compared to a normal run. So:
  //
  //   * HIPDNN_EP_PERF=1 -- accurate per-phase breakdown, sub-real TPS.
  //     Use when you need the H2D / Compute / D2H split.
  //   * HIPDNN_EP_DEBUG=1 -- log-only, no sync, real-throughput TPS.
  //     Use when you want traces but care about wall-clock perf.
  //
  // PERF intentionally no longer inherits from DEBUG (see
  // hipdnn_ep_perf_enabled() in debug_log.h) so adding debug printfs
  // doesn't silently re-impose the sync penalty.
  if (hipdnn_ep_perf_enabled() && index == 0) {
    perf_ensure_events();
    // Flush the previous inference's window (if any). inference_num > 0
    // means we've already record(h2d_start)'d at least once, so the events
    // are valid to query. Using inference_num instead of "h2d_count > 0"
    // keeps this working under Option A, where every input may take the
    // alias fast path and accumulate zero H2D bytes.
    if (g_perf.initialized && g_perf.inference_num > 0) {
      (void)hipStreamSynchronize(static_cast<hipStream_t>(state->stream));
      float h2d_ms = 0, compute_ms = 0, d2h_ms = 0;
      perf_resolve_spans(&h2d_ms, &compute_ms, &d2h_ms);
      const float total_ms = h2d_ms + compute_ms + d2h_ms;
      RUNTIME_PERF_LOG("[PERF] #%u: H2D %zut/%.1fMB | "
                       "D2H %zut/%.1fMB | Total %.2fms\n",
                       g_perf.inference_num, g_perf.h2d_count,
                       g_perf.h2d_bytes / 1048576.0, g_perf.d2h_count,
                       g_perf.d2h_bytes / 1048576.0, total_ms);
      // Chrome trace: add the just-closed inference's pipeline phase spans
      // (H2D / Compute / D2H) on their own tracks. No-op unless tracing is on.
      op_profile_add_io_spans(static_cast<OpProfileState *>(state->op_profile),
                              h2d_ms, (int64_t)g_perf.h2d_bytes, compute_ms,
                              d2h_ms, (int64_t)g_perf.d2h_bytes);
    }
    g_perf.h2d_bytes = 0;
    g_perf.h2d_count = 0;
    g_perf.d2h_bytes = 0;
    g_perf.d2h_count = 0;
    g_perf.h2d_end_recorded = false;
    g_perf.d2h_start_recorded = false;
    (void)hipEventRecord(g_perf.h2d_start,
                         static_cast<hipStream_t>(state->stream));
    op_profile_reset(static_cast<OpProfileState *>(state->op_profile));
    g_perf.inference_num++; // marks "window opened"; flush above guards on this
  }

  // H2D transfer (skipped on the alias fast path — caller's buffer is
  // already GPU-accessible, no copy needed).
  if (!alias_caller_buffer) {
    if (hipMemcpyAsync(gpu_ptr, tensor->data, size_bytes, hipMemcpyHostToDevice,
                       static_cast<hipStream_t>(state->stream)) != hipSuccess) {
      fprintf(stderr, "hipdnn_ep_tensor_prepare_input: H2D transfer failed\n");
      HIP_CLEANUP(hipFree(gpu_ptr));
      return HIPDNN_EP_ERR_H2D_TRANSFER_FAILED;
    }

    // PERF: accumulate H2D bytes (only the actual copy, not aliased buffers)
    if (hipdnn_ep_perf_enabled()) {
      g_perf.h2d_bytes += size_bytes;
      g_perf.h2d_count++;
    }
  }

  // Populate output buffer
  out_buffer->gpu_ptr = gpu_ptr;
  out_buffer->host_ptr = tensor->data;
  out_buffer->shape_ptr = tensor->shape;
  out_buffer->rank = tensor->rank;
  out_buffer->size_bytes = size_bytes;
  out_buffer->is_pooled = false;
  out_buffer->is_aliased = alias_caller_buffer;

  // PERF: close the H2D window after every input (last one wins). The
  // generated main_graph gives us no end-of-marshalling hook -- the same
  // reason the flush above piggy-backs on prepare_input(0) -- so re-recording
  // is how the event ends up after the last H2D copy. Re-recording is cheap
  // and, unlike gating on "is this the last input?", it cannot leave the event
  // unrecorded and make the H2D/Compute queries fail.
  if (hipdnn_ep_perf_enabled() && g_perf.initialized) {
    (void)hipEventRecord(g_perf.h2d_end,
                         static_cast<hipStream_t>(state->stream));
    g_perf.h2d_end_recorded = true;
  }

  check_gcnarch("AFTER prepare_input");
  return HIPDNN_EP_SUCCESS;
}

// Finalize output tensor: D2H transfer, sync, release buffer
int hipdnn_ep_tensor_finalize_output(RuntimeState *state,
                                     TensorBuffer *buffer) {
  if (!state) {
    fprintf(stderr, "hipdnn_ep_tensor_finalize_output: null state\n");
    return HIPDNN_EP_ERR_NULL_POINTER;
  }
  if (!buffer) {
    fprintf(stderr, "hipdnn_ep_tensor_finalize_output: null buffer\n");
    return HIPDNN_EP_ERR_NULL_POINTER;
  }

  // Empty output (zero-sized dim): nothing to copy, nothing to release.
  // prepare_output set gpu_ptr=nullptr and size_bytes=0 in this case.
  if (buffer->size_bytes == 0) {
    return HIPDNN_EP_SUCCESS;
  }

  int result = HIPDNN_EP_SUCCESS;

  // PERF: record D2H start on first output finalize (after all compute).
  // We always record, even on the alias fast path, so the [PERF] D2H window
  // is well-defined; aliased outputs just don't add bytes to the accumulator.
  // Gating on the flag rather than on d2h_count keeps "first finalize" honest
  // when every output takes the alias fast path and never bumps the counter.
  if (hipdnn_ep_perf_enabled() && !g_perf.d2h_start_recorded &&
      g_perf.initialized) {
    (void)hipEventRecord(g_perf.d2h_start,
                         static_cast<hipStream_t>(state->stream));
    g_perf.d2h_start_recorded = true;
  }

  // D2H transfer (async -- sync happens once after all outputs).
  // Skipped on the alias fast path: gpu_ptr already points into the caller's
  // GPU-accessible host_ptr (same physical pages on AMD APU mapped pinned
  // memory), so the kernel has already written the result; no copy needed.
  if (!buffer->is_aliased) {
    if (hipMemcpyAsync(buffer->host_ptr, buffer->gpu_ptr, buffer->size_bytes,
                       hipMemcpyDeviceToHost,
                       static_cast<hipStream_t>(state->stream)) != hipSuccess) {
      fprintf(stderr,
              "hipdnn_ep_tensor_finalize_output: D2H transfer failed\n");
      result = HIPDNN_EP_ERR_D2H_TRANSFER_FAILED;
      // Continue to cleanup even on error (best-effort)
    }

    // PERF: accumulate D2H bytes (only the actual copies, not aliased)
    if (hipdnn_ep_perf_enabled()) {
      g_perf.d2h_bytes += buffer->size_bytes;
      g_perf.d2h_count++;
    }
  }

  // PERF: re-record d2h_end after every finalize_output (aliased or not).
  // The "real" last call wins; in-between records are cheap and let us avoid
  // having to know which finalize_output is the last one (the MLIR-emitted
  // main_graph does not signal end-of-inference back to us, see
  // prepare_input flush logic).
  if (hipdnn_ep_perf_enabled() && g_perf.initialized) {
    (void)hipEventRecord(g_perf.d2h_end,
                         static_cast<hipStream_t>(state->stream));
  }

  // Return buffer to pool only if we own it. Aliased buffers are owned by
  // the caller (e.g. OGA's KV cache OrtValue under path A); freeing them
  // would corrupt the caller's allocation.
  if (!buffer->is_aliased) {
    pool_release(buffer->gpu_ptr, buffer->size_bytes);
  }
  buffer->gpu_ptr = nullptr;
  buffer->is_aliased = false;

  return result;
}

// Synchronize GPU stream once (called after all finalize_output calls).
int hipdnn_ep_stream_sync(RuntimeState *state) {
  // Per-Compute entry trace; gated on HIPDNN_EP_DEBUG to keep the hot path
  // silent (fires once per Compute -> tens of thousands of lines on a
  // multi-token decode).
  RUNTIME_DEBUG_LOG("[stream_sync] enter state=%p\n", (void *)state);
  if (!state) {
    fprintf(stderr, "hipdnn_ep_stream_sync: null state\n");
    return HIPDNN_EP_ERR_NULL_POINTER;
  }
  // The caller waits for the stream itself (hipdnn_ep_state_defer_completion).
  if (state->defer_completion) {
#if defined(HIPDNN_EP_REAL_RUNTIME)
    // Being captured into a HIP graph (hipep_backend's HIPEP_BACKEND_GRAPH):
    // the prefetch stream forked from the captured stream (each prefetch
    // waits for an event of it) must join it before the capture ends.
    hipStream_t stream = static_cast<hipStream_t>(state->stream);
    if (state->prefetch_stream && hipdnn_ep_graph_capturing(stream)) {
      hipEvent_t join = state->prefetch_events[state->prefetch_event_next];
      state->prefetch_event_next =
          (state->prefetch_event_next + 1) %
          static_cast<int>(std::size(state->prefetch_events));
      if (hipEventRecord(join, state->prefetch_stream) != hipSuccess ||
          hipStreamWaitEvent(stream, join, 0) != hipSuccess)
        return HIPDNN_EP_ERR_STREAM_SYNC_FAILED;
    }
#endif
    return HIPDNN_EP_SUCCESS;
  }

  // PERF: close any window the callbacks above left open, then record D2H end
  // (after all D2H copies queued). Under the output-allocator ABI the
  // generated graph calls only prepare_input and stream_sync -- outputs are
  // runtime-owned, so finalize_output never runs and would otherwise leave
  // d2h_start unrecorded, collapsing the Compute and D2H spans into failed
  // queries. Recording here makes Compute span the whole kernel sequence and
  // D2H degenerate (~0), which is the truth when nothing is copied back.
  if (hipdnn_ep_perf_enabled() && g_perf.initialized) {
    hipStream_t stream = static_cast<hipStream_t>(state->stream);
    if (!g_perf.h2d_end_recorded) {
      (void)hipEventRecord(g_perf.h2d_end, stream);
      g_perf.h2d_end_recorded = true;
    }
    if (!g_perf.d2h_start_recorded) {
      (void)hipEventRecord(g_perf.d2h_start, stream);
      g_perf.d2h_start_recorded = true;
    }
    (void)hipEventRecord(g_perf.d2h_end, stream);
  }

  if (hipStreamSynchronize(static_cast<hipStream_t>(state->stream)) !=
      hipSuccess) {
    fprintf(stderr, "hipdnn_ep_stream_sync: stream sync failed\n");
    return HIPDNN_EP_ERR_STREAM_SYNC_FAILED;
  }
  state->pending_sync = false;

  // PERF: compute and log timing breakdown
  if (hipdnn_ep_perf_enabled() && g_perf.initialized) {
    float h2d_ms = 0, compute_ms = 0, d2h_ms = 0;
    perf_resolve_spans(&h2d_ms, &compute_ms, &d2h_ms);
    float total_ms = h2d_ms + compute_ms + d2h_ms;

    // inference_num is owned by the window-opening side (prepare_input), so
    // this line and the one-line flush of the same inference agree instead of
    // reporting two numbers two apart.
    fprintf(stderr,
            "[PERF] inference #%u:\n"
            "  H2D:     %zu tensors, %zu bytes (%.1f MB), %.2f ms\n"
            "  Compute: %.2f ms\n"
            "  D2H:     %zu tensors, %zu bytes (%.1f MB), %.2f ms\n"
            "  Total:   %.2f ms  (H2D %.1f%% | Compute %.1f%% | D2H %.1f%%)\n",
            g_perf.inference_num, g_perf.h2d_count, g_perf.h2d_bytes,
            (double)g_perf.h2d_bytes / (1024.0 * 1024.0), h2d_ms, compute_ms,
            g_perf.d2h_count, g_perf.d2h_bytes,
            (double)g_perf.d2h_bytes / (1024.0 * 1024.0), d2h_ms, total_ms,
            total_ms > 0 ? (h2d_ms / total_ms * 100.0) : 0.0,
            total_ms > 0 ? (compute_ms / total_ms * 100.0) : 0.0,
            total_ms > 0 ? (d2h_ms / total_ms * 100.0) : 0.0);
    // Per-op resolve+print was moved out of the hot path -- the EP now
    // calls hipdnn_ep_runtime_flush_op_profile() after its wall_ms window
    // closes, so the N x hipEventElapsedTime + std::map + fprintf cost no
    // longer inflates the Compute() latency that drives TPS measurements.
  }

  return HIPDNN_EP_SUCCESS;
}

namespace {
// Store the tracking links alongside the allocation, with malloc's alignment
// preserved for the actual payload.
struct alignas(std::max_align_t) GraphHostAllocation {
  void *next;
  void **previousLink;
};
} // namespace

void *hipdnn_ep_graph_host_alloc(void **head, size_t bytes) {
  if (bytes > std::numeric_limits<size_t>::max() - sizeof(GraphHostAllocation))
    return nullptr;
  void *storage = std::malloc(sizeof(GraphHostAllocation) + bytes);
  if (!storage)
    return nullptr;
  auto *node = new (storage) GraphHostAllocation{*head, head};
  if (auto *next = static_cast<GraphHostAllocation *>(node->next))
    next->previousLink = &node->next;
  *head = node;
  return node + 1;
}

void hipdnn_ep_graph_host_free(void *ptr) {
  if (!ptr)
    return;
  auto *node = static_cast<GraphHostAllocation *>(ptr) - 1;
  *node->previousLink = node->next;
  if (auto *next = static_cast<GraphHostAllocation *>(node->next))
    next->previousLink = node->previousLink;
  std::free(node);
}

void hipdnn_ep_graph_host_cleanup(RuntimeState *state, void **head) {
  if (!*head)
    return;
  (void)hipdnn_ep_stream_sync(state);
  while (auto *node = static_cast<GraphHostAllocation *>(*head)) {
    *head = node->next;
    std::free(node);
  }
}

// Release input tensor buffer (no D2H transfer needed)
void hipdnn_ep_tensor_free_input(RuntimeState *state, TensorBuffer *buffer) {
  (void)state;
  if (!buffer) {
    fprintf(stderr, "hipdnn_ep_tensor_free_input: null buffer\n");
    return;
  }

  // Empty input (size_bytes == 0, e.g. KV cache with past_sequence_length==0
  // on prefill): no pool allocation was made; nothing to release.
  if (buffer->size_bytes == 0) {
    buffer->gpu_ptr = nullptr;
    return;
  }

  // Return buffer to pool only if we own it. Aliased buffers are owned by
  // the caller (e.g. OGA's KV cache OrtValue under path A); freeing them
  // would corrupt the caller's allocation.
  if (!buffer->is_aliased) {
    pool_release(buffer->gpu_ptr, buffer->size_bytes);
  }
  buffer->gpu_ptr = nullptr;
  buffer->is_aliased = false;
}

//===----------------------------------------------------------------------===//
// TensorBuffer Field Accessors (Opaque Pattern)
//===----------------------------------------------------------------------===//

void *hipdnn_ep_tensor_buffer_get_gpu_ptr(TensorBuffer *buffer) {
  assert(buffer && "get_gpu_ptr: null buffer");
  return buffer ? buffer->gpu_ptr : nullptr;
}

void *hipdnn_ep_tensor_buffer_get_host_ptr(TensorBuffer *buffer) {
  assert(buffer && "get_host_ptr: null buffer");
  return buffer ? buffer->host_ptr : nullptr;
}

int64_t *hipdnn_ep_tensor_buffer_get_shape_ptr(TensorBuffer *buffer) {
  assert(buffer && "get_shape_ptr: null buffer");
  return buffer ? buffer->shape_ptr : nullptr;
}

size_t hipdnn_ep_tensor_buffer_get_rank(TensorBuffer *buffer) {
  assert(buffer && "get_rank: null buffer");
  return buffer ? buffer->rank : 0;
}

size_t hipdnn_ep_tensor_buffer_get_size_bytes(TensorBuffer *buffer) {
  assert(buffer && "get_size_bytes: null buffer");
  return buffer ? buffer->size_bytes : 0;
}
