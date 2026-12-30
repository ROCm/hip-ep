/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */
#ifndef HIP_EP_RUNTIME_H
#define HIP_EP_RUNTIME_H

#include "hip/datatype_abi.h"
#include "hip/elementwise_abi.h"
#include "hip/qmoe_abi.h"
#include "hipdnn_ep_errors.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// The HIPDNN_EP_DATATYPE_* identifiers come from hip/datatype_abi.h, which the
// compiler includes as well so neither side can redefine a value on its own.

//===----------------------------------------------------------------------===//
// Backend-Independent Tensor Operation Identifiers
//===----------------------------------------------------------------------===//
//
// Same design as data types above -- our own values, mapped explicitly to
// library-specific ops in each backend.
//===----------------------------------------------------------------------===//

#define HIPDNN_EP_TENSOR_OP_MUL 0 // element-wise multiply
#define HIPDNN_EP_TENSOR_OP_ADD 1 // element-wise add
#define HIPDNN_EP_TENSOR_OP_MIN 2 // element-wise min
#define HIPDNN_EP_TENSOR_OP_MAX 3 // element-wise max

// Must match HipdnnQElementwiseKind in
// lib/Conversion/HipToLLVM/HipToLLVMUtils.h
#define HIPDNN_EP_QELEMENTWISE_ADD 0
#define HIPDNN_EP_QELEMENTWISE_MUL 1

static inline const char *hipdnn_ep_tensor_op_name(int64_t op) {
  switch (op) {
  case HIPDNN_EP_TENSOR_OP_MUL:
    return "mul";
  case HIPDNN_EP_TENSOR_OP_ADD:
    return "add";
  case HIPDNN_EP_TENSOR_OP_MIN:
    return "min";
  case HIPDNN_EP_TENSOR_OP_MAX:
    return "max";
  default:
    return "unknown";
  }
}

static inline const char *hipdnn_ep_qelementwise_kind_name(int64_t kind) {
  switch (kind) {
  case HIPDNN_EP_QELEMENTWISE_ADD:
    return "qadd";
  case HIPDNN_EP_QELEMENTWISE_MUL:
    return "qmul";
  default:
    return "qelementwise_unknown";
  }
}

static inline int64_t hipdnn_ep_datatype_size(int64_t data_type) {
  switch (data_type) {
  case HIPDNN_EP_DATATYPE_FLOAT:
    return 4;
  case HIPDNN_EP_DATATYPE_HALF:
    return 2;
  case HIPDNN_EP_DATATYPE_BFLOAT16:
    return 2;
  case HIPDNN_EP_DATATYPE_INT32:
    return 4;
  case HIPDNN_EP_DATATYPE_INT64:
    return 8;
  case HIPDNN_EP_DATATYPE_INT8:
    return 1;
  case HIPDNN_EP_DATATYPE_UINT8:
    return 1;
  case HIPDNN_EP_DATATYPE_DOUBLE:
    return 8;
  case HIPDNN_EP_DATATYPE_INT16:
    return 2;
  case HIPDNN_EP_DATATYPE_UINT16:
    return 2;
  case HIPDNN_EP_DATATYPE_FLOAT8E4M3FN:
    return 1;
  case HIPDNN_EP_DATATYPE_BOOL:
    return 1;
  default:
    return -1;
  }
}

static inline bool hipdnn_ep_datatype_is_integer(int64_t data_type) {
  switch (data_type) {
  case HIPDNN_EP_DATATYPE_INT8:
  case HIPDNN_EP_DATATYPE_UINT8:
  case HIPDNN_EP_DATATYPE_INT16:
  case HIPDNN_EP_DATATYPE_UINT16:
  case HIPDNN_EP_DATATYPE_INT32:
  case HIPDNN_EP_DATATYPE_INT64:
    return true;
  default:
    return false;
  }
}

static inline const char *hipdnn_ep_datatype_name(int64_t data_type) {
  switch (data_type) {
  case HIPDNN_EP_DATATYPE_FLOAT:
    return "f32";
  case HIPDNN_EP_DATATYPE_HALF:
    return "f16";
  case HIPDNN_EP_DATATYPE_BFLOAT16:
    return "bf16";
  case HIPDNN_EP_DATATYPE_INT32:
    return "i32";
  case HIPDNN_EP_DATATYPE_INT64:
    return "i64";
  case HIPDNN_EP_DATATYPE_INT8:
    return "i8";
  case HIPDNN_EP_DATATYPE_UINT8:
    return "ui8";
  case HIPDNN_EP_DATATYPE_DOUBLE:
    return "f64";
  case HIPDNN_EP_DATATYPE_INT16:
    return "i16";
  case HIPDNN_EP_DATATYPE_UINT16:
    return "ui16";
  case HIPDNN_EP_DATATYPE_FLOAT8E4M3FN:
    return "f8E4M3FN";
  case HIPDNN_EP_DATATYPE_BOOL:
    return "bool";
  default:
    return "unknown";
  }
}

//===----------------------------------------------------------------------===//
// Global pool reduction modes (must match kGlobalPool* in HipToLLVMUtils.h).
//===----------------------------------------------------------------------===//

#define HIPDNN_EP_GLOBAL_POOL_AVERAGE 0
#define HIPDNN_EP_GLOBAL_POOL_MAX 1
#define HIPDNN_EP_GLOBAL_POOL_LP 2

static inline const char *hipdnn_ep_global_pool_mode_name(int64_t mode) {
  switch (mode) {
  case HIPDNN_EP_GLOBAL_POOL_AVERAGE:
    return "global_avg_pool";
  case HIPDNN_EP_GLOBAL_POOL_MAX:
    return "global_max_pool";
  case HIPDNN_EP_GLOBAL_POOL_LP:
    return "global_lp_pool";
  default:
    return "global_pool_unknown";
  }
}

//===----------------------------------------------------------------------===//
// Window-pool reduction modes (must match kPool* in
// include/hip/Dialect/Hip/IR/HipDialect.h).
//===----------------------------------------------------------------------===//

#define HIPDNN_EP_POOL_AVERAGE 0
#define HIPDNN_EP_POOL_MAX 1
#define HIPDNN_EP_POOL_LP 2

static inline const char *hipdnn_ep_pool_mode_name(int64_t mode) {
  switch (mode) {
  case HIPDNN_EP_POOL_AVERAGE:
    return "avg_pool";
  case HIPDNN_EP_POOL_MAX:
    return "max_pool";
  case HIPDNN_EP_POOL_LP:
    return "lp_pool";
  default:
    return "pool_unknown";
  }
}

// Opaque handle for runtime state
typedef struct RuntimeState RuntimeState;

//===----------------------------------------------------------------------===//
// RuntimeState: Opaque Execution State
//===----------------------------------------------------------------------===//
//
// RuntimeState encapsulates GPU execution resources (stream, library handles,
// model constants). Generated code treats it as opaque void*, runtime library
// owns the internal structure.
//
// Design rationale: Opaque pointer pattern allows runtime to evolve internal
// layout without breaking generated code.
//
// Lifecycle: init -> use -> cleanup (must call in this order)
// Thread safety: Not thread-safe (one inference per state at a time)
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Output Allocator Contract
//===----------------------------------------------------------------------===//
//
// The EP sets an output allocator before inference_compute; the generated
// main_graph gets each output buffer from it once the output shape is known
// (this is what hip.alloc_output -> hipdnn_ep_alloc_output does).
//
// Call flow:
//   MlirCustomOp::Compute
//     -> hipdnn_ep_set_output_allocator(state, &alloc)   (EP installs)
//     -> inference_compute(state, inputs)                (2-arg, no out span)
//        -> main_graph -> main_graph_internal -> ...
//           -> hipdnn_ep_alloc_output(state, out_idx, shape, rank, elem)
//                -> alloc.allocate(self, ...)            (= EP callback)
//                     -> GetOutput(shape)               (GPU zero-copy /
//                                                         host scratch + D2H)
//     -> set_output_allocator(nullptr); completeness check; host D2H
//
// ABI: this struct crosses the model.dll <-> EP boundary. Its layout is a fixed
// contract, locked by static_asserts and mirrored by an identical EP-side copy
// -- same convention as tensor_t below. There is intentionally no size/version
// field: a layout change is an ABI break, handled by rebuilding the model.dll
// (deleting the stale cached DLLs), the same as any other runtime change.
// A model.dll built before this contract simply lacks the exported setter, so
// the EP's GetProcAddress returns null and it no-ops.
typedef struct {
  void *self; // opaque EP context (borrowed; runtime never owns/frees)
  void *(*allocate)(void *self, int64_t out_idx, const int64_t *shape,
                    int64_t rank, int64_t elem_size);
} hipdnn_output_allocator_t;

// Compile-time layout lock (mirrors the tensor_t static_assert idiom below).
// The EP-side copy must carry the same asserts.
static_assert(offsetof(hipdnn_output_allocator_t, self) == 0,
              "self must remain first -- update all "
              "hipdnn_output_allocator_t copies");

// Export attribute for runtime entry points the EP resolves by name. dllexport
// keeps the symbol alive through LLVM optimization in the bitcode build (the
// export_symbols /EXPORT list in CompilerDriver.cpp runs after opt and cannot
// resurrect an uncalled symbol). Must be applied to BOTH the declaration and
// the definition: output_allocator.cpp is also compiled natively by MSVC for
// the GPU-free unit test, and MSVC rejects a decl/def mismatch (C2375). The
// unit-test build defines HIPDNN_EP_RT_NO_EXPORT to drop the attribute.
#if defined(_WIN32) && !defined(HIPDNN_EP_RT_NO_EXPORT)
#define HIPDNN_EP_RT_EXPORT __declspec(dllexport)
#else
#define HIPDNN_EP_RT_EXPORT
#endif

// EP -> model.dll (exported), installs the allocator before inference_compute.
// `state` is RuntimeState* to match every other state entry point; the EP side
// resolves this by name and treats state as an opaque void* (pointer-
// compatible), exactly like hipdnn_ep_runtime_begin_compute.
HIPDNN_EP_RT_EXPORT void
hipdnn_ep_set_output_allocator(RuntimeState *state,
                               const hipdnn_output_allocator_t *allocator);

// generated main_graph -> runtime (internal), forwards to the installed
// callback. Returns a generic address-space-0 device pointer (the lowering
// casts to the memref's address space). Returns null if none is installed.
void *hipdnn_ep_alloc_output(RuntimeState *state, int64_t out_idx,
                             const int64_t *shape, int64_t rank,
                             int64_t elem_size);

// Initialize runtime state with external constant storage via FileSystem.
// Used when compiled with hip_compile_with_fs.
// Reads constants_filename and constant_sizes from the FlatBuffers blob
// (HipModelMetaInfo schema), opens the file via fs, reads each constant
// sequentially, uploads each to GPU via hipMalloc+hipMemcpy.
//   out_state:     Pointer to receive allocated RuntimeState
//   fs:            morphizen::FileSystem* (void* for C ABI) - must not be null
//   metadata_blob: FlatBuffers binary blob (HipModelMetaInfo) baked into DLL
//   blob_size:     Size of metadata_blob in bytes
//   config:        hipdnn_ep_init_config* (hip/init_config_abi.h) carrying the
//                  session's provider options, or null. Kept const void* here
//                  so ordinary runtime TUs do not pull that ABI in.
// Return codes: 0=success, 1=alloc/read error, 2-11=GPU/runtime init error
int hipdnn_ep_state_init_with_fs(RuntimeState **out_state, void *fs,
                                 const void *metadata_blob, size_t blob_size,
                                 const void *config);

// Cleanup runtime state (destroys handles, frees memory)
// Best-effort cleanup - continues even if individual operations fail
// Returns 0 always (best-effort)
int hipdnn_ep_state_cleanup(RuntimeState *state);

// Get GPU stream from state (for passing to HIP operations)
// Returns: hipStream_t cast to void* (NULL on error)
// Ownership: Caller does NOT own stream (destroyed in cleanup)
void *hipdnn_ep_state_get_stream(RuntimeState *state);

// Temporarily use a caller-owned stream for serialized inference dispatch.
// Restore the returned owned stream before doing any state cleanup.
HIPDNN_EP_RT_EXPORT void *hipdnn_ep_runtime_exchange_stream(RuntimeState *state,
                                                            void *stream);

// Current inference session stream (hipStream_t as void*), set per Compute by
// hipdnn_ep_runtime_begin_compute. Lets ABI-fixed runtime helpers that don't
// receive `state` -- notably memrefCopy (MLIR memref.copy lowering) -- issue
// their work on the session stream instead of the default/null stream (0).
// Default-stream work serializes with the session stream (legacy implicit
// sync) and shows up as GPU idle in the prefill profile. Returns NULL before
// the first begin_compute on this thread (callers fall back to stream 0).
//
// Defined in the natively-compiled tls_stream.cpp (NOT runtime.bc) so the
// thread_local storage stays out of the JIT'd module; exported so the JIT's
// process search generator can resolve it from the host.
HIPDNN_EP_RT_EXPORT void *hipdnn_ep_get_current_stream(void);

// Publishes the session stream for hipdnn_ep_get_current_stream. Called by
// hipdnn_ep_runtime_begin_compute (and cleared on stream teardown). Lives in
// tls_stream.cpp alongside the getter.
HIPDNN_EP_RT_EXPORT void hipdnn_ep_set_current_stream(void *stream);

// Optional host-native ROCTx bridge used by OP_PROFILE scopes. The bridge
// dynamically resolves ROCTx only when HIPDNN_EP_ROCTX is enabled, so these
// calls are safe no-ops when no ROCTx runtime is available. Kept outside
// runtime.bc for the same JIT/native-model dual-path reason as tls_stream.cpp.
// push returns the ROCTx nesting level, or a negative value when disabled.
// enabled returns nonzero once the range API has been resolved, so callers can
// skip building a range label when nothing would record it.
HIPDNN_EP_RT_EXPORT int hipdnn_ep_roctx_range_push(const char *name);
HIPDNN_EP_RT_EXPORT void hipdnn_ep_roctx_range_pop(void);
HIPDNN_EP_RT_EXPORT int hipdnn_ep_roctx_enabled(void);
// Instant ROCTx mark naming the step whose launches follow, inside an
// operator range. No-op when ROCTx is off or the library has no roctxMarkA.
HIPDNN_EP_RT_EXPORT void hipdnn_ep_roctx_mark(const char *name);

// Process-wide registry of QMoE expert caches (qmoe_cache_registry.cpp, native
// for the same reason as tls_stream.cpp). Each RuntimeState sizes its expert
// cache from the device memory free at its first QMoE call, so another session
// or partition on the device may later find no room for its transients; an
// out-of-memory allocation in any of them may reclaim an idle pool. A
// native model DLL links its own copy and sees only its own caches.
//
// The callback reclaims a pool and returns the bytes freed. It runs outside
// the registry lock; until it returns, marking that owner
// busy or unregistering it waits, so it must not do either itself.
HIPDNN_EP_RT_EXPORT void
hipdnn_ep_qmoe_cache_register(void *owner, int device,
                              size_t (*release)(void *owner, size_t bytes));
HIPDNN_EP_RT_EXPORT void hipdnn_ep_qmoe_cache_unregister(void *owner);
// A busy owner's cache is not released.
HIPDNN_EP_RT_EXPORT void hipdnn_ep_qmoe_cache_set_busy(void *owner, int busy);
// Reclaims one pool on `device` from an idle cache, `preferred`'s first.
HIPDNN_EP_RT_EXPORT size_t hipdnn_ep_qmoe_cache_release_one(int device,
                                                            void *preferred,
                                                            size_t bytes);

// Get the retained session hipBLASLt handle for ABI compatibility.
// Returns: hipblasLtHandle_t cast to void* (NULL on error)
// Ownership: Caller does NOT own handle (destroyed in cleanup)
void *hipdnn_ep_state_get_hipblas_handle(RuntimeState *state);

// Get buffer from memory pool by index
// Returns: GPU pointer at pool_base + buffer_offsets[index] (NULL on error)
// Ownership: Caller does NOT own pointer (freed in cleanup)
void *hipdnn_ep_get_buffer_from_pool(RuntimeState *state, size_t index);

// Get the base pointer of one of the runtime's GPU memory pools, growing it
// if needed. Called from PoolAllocs-generated code, once per emitted
// hip.get_pool, at the start of each inference.
//
// `domain_id` selects which pool to access: hip-pool-allocs partitions the
// function's pooled allocs into independent dominance domains and emits one
// hip.get_pool per domain (id starts at 0). Domain 0 inherits the legacy
// single-pool semantics — its pool was eagerly sized by hipdnn_ep_pool_init
// using the static buffer offsets, so single-domain models are bit-identical
// to the pre-multi-domain runtime. Domains 1..N start with size 0 and grow
// lazily on their first call here.
//
// When `needed_size` exceeds the selected domain's current allocation, that
// pool is grown via stream-sync + hipFree + hipMalloc. Pools never shrink and
// are independent across domains: growing domain N does not touch domain M.
//
// There is no compile-time cap on `domain_id`: the per-domain arrays are
// themselves grown on demand the first time a higher id is seen (a cold-path
// event on the first inference). A negative `domain_id` returns NULL with a
// stderr diagnostic (it would indicate a compiler bug — ids start at 0).
//
// Returns: GPU base pointer for the selected domain (NULL on bad domain_id
//          or allocation failure).
void *hipdnn_ep_get_pool_base(RuntimeState *state, int domain_id,
                              size_t needed_size);

// Get the host-mapped scratch buffer base, growing it if needed. Called from
// hip.get_host_scratch (emitted by hip-materialize-host-scalars) once per
// inference for tiny host-fed scalar memrefs that would otherwise land in the
// GPU pool. Memory is hipHostMalloc(hipHostMallocMapped) - host-writable AND
// GPU-readable via the device pointer mapping. Grow semantics mirror
// hipdnn_ep_get_pool_base: stream-synced hipHostFree + hipHostMalloc; never
// shrinks.
// Returns: host-mapped base pointer (NULL on allocation failure)
void *hipdnn_ep_get_host_scratch_base(RuntimeState *state, size_t needed_size);

// Shared workspace for stream-ordered operators (MatMul, GQA, QMoE).
void *hipdnn_ep_state_get_workspace(RuntimeState *state);
size_t hipdnn_ep_state_get_workspace_size(RuntimeState *state);
int hipdnn_ep_state_ensure_workspace(RuntimeState *state, size_t needed_size);
// Optional scratch may use spare memory without reclaiming expert pools.
int hipdnn_ep_state_try_workspace(RuntimeState *state, size_t needed_size);

// Pinned host mirror for QMoE routing readback.
void *hipdnn_ep_state_get_qmoe_host_scratch(RuntimeState *state);
int hipdnn_ep_state_ensure_qmoe_host_scratch(RuntimeState *state,
                                             size_t needed_size);

// Per-session scratch for wrap_qmoe_amd (com.amd QMoE / LatentMoE)
// transient buffers, independent of the shared workspace.
void *hipdnn_ep_state_get_qmoe_amd_scratch(RuntimeState *state);
int hipdnn_ep_state_ensure_qmoe_amd_scratch(RuntimeState *state,
                                            size_t needed_size);
void *hipdnn_ep_state_get_qmoe_amd_host_scratch(RuntimeState *state);
int hipdnn_ep_state_ensure_qmoe_amd_host_scratch(RuntimeState *state,
                                                 size_t needed_size);

// Per-session convolution workspace pool. wrap_conv takes the partial-sum
// workspace for split-K plans of hip_conv from it, through an allocation
// callback, only for the shapes that use one. Lazily grown via
// hipdnn_ep_state_ensure_conv_scratch (same policy as the shared workspace:
// never shrinks, freed in hipdnn_ep_state_cleanup). Single buffer reused across
// all convolutions in the session -- safe because the stream is serialised.
// See runtime_state_internal.h.
void *hipdnn_ep_state_get_conv_scratch(RuntimeState *state);
int hipdnn_ep_state_ensure_conv_scratch(RuntimeState *state,
                                        size_t needed_size);

// Per-session scratch for wrap_qlpnormalization intermediate tensors and
// scalar parameters. A single contiguous device allocation is shared by all
// instances on the session stream, grows on demand, and never shrinks.
void *hipdnn_ep_state_get_qlpnormalization_scratch(RuntimeState *state);
int hipdnn_ep_state_ensure_qlpnormalization_scratch(RuntimeState *state,
                                                    size_t needed_size);

// Reads `bytes` of `data` on a side stream after the work the state's stream
// has so far, nothing waiting on it: weights a later projection reads land in
// the last-level cache while the work in between leaves the memory idle.
int hipdnn_ep_state_prefetch(RuntimeState *state, const void *data,
                             size_t bytes);

// Per-session scratch for wrap_qsigmoid: one f32 workspace plus device
// scalars for the Q/DQ kernels. Same grow-on-demand, never-shrink policy
// as conv_scratch; lazily allocated on first call, freed in cleanup.
void *hipdnn_ep_state_get_qsigmoid_scratch(RuntimeState *state);

// At least `count` zero counters for the K-quant products that quantize
// their own outputs (hip_kquant_*_q8out), which leave them zero; null on
// failure. Grows, never shrinks; freed in cleanup.
unsigned *hipdnn_ep_state_get_q8_block_counters(RuntimeState *state,
                                                size_t count);
int hipdnn_ep_state_ensure_qsigmoid_scratch(RuntimeState *state,
                                            size_t needed_size);

// Per-session scratch for the W4A8 dp4a matmul_nbits decode path
// (hip_matmul_nbits_dp4a). One contiguous device buffer holding the quantized
// activation row (int8) plus the per-group activation scales (float). Lazily
// grown via hipdnn_ep_state_ensure_matmul_dp4a_scratch (same policy as
// conv_scratch: never shrinks, freed in hipdnn_ep_state_cleanup). Single buffer
// reused across all matmul_nbits calls in the session -- safe because the
// stream is serialised. See runtime_state_internal.h for design rationale.
void *hipdnn_ep_state_get_matmul_dp4a_scratch(RuntimeState *state);
int hipdnn_ep_state_ensure_matmul_dp4a_scratch(RuntimeState *state,
                                               size_t needed_size);

// Per-session scratch for hip.matmul_nbits_group's multi-row SiLU path (the
// up projection before it is combined with the gate). Optional merged
// projections pass may_reclaim=0 so a failed probe leaves experts in place.
void *hipdnn_ep_state_get_matmul_group_scratch(RuntimeState *state);
int hipdnn_ep_state_ensure_matmul_group_scratch(RuntimeState *state,
                                                size_t needed_size,
                                                bool may_reclaim);

// Per-session scratch for split-row ReduceSum/ReduceMean (fp32 partial sums).
// Same policy as the scratch buffers above: grown on demand, never shrunk,
// freed in hipdnn_ep_state_cleanup.
void *hipdnn_ep_state_get_reduce_scratch(RuntimeState *state);
int hipdnn_ep_state_ensure_reduce_scratch(RuntimeState *state,
                                          size_t needed_size);

// Per-session scratch for the linear-attention chunk-parallel gated_delta
// prefill (hip_linear_attention_prefill_chunked). Lazily grown via
// hipdnn_ep_state_ensure_la_scratch (same policy as conv_scratch: never
// shrinks, freed in hipdnn_ep_state_cleanup). Single buffer reused across all
// linear-attention layers in the session -- safe because the stream is
// serialised. See runtime_state_internal.h for design rationale.
void *hipdnn_ep_state_get_la_scratch(RuntimeState *state);
int hipdnn_ep_state_ensure_la_scratch(RuntimeState *state, size_t needed_size);

// Per-session scratch for hip_paged_attention: metadata staging plus the
// context-split partials. Same policy as la_scratch: grown on demand, never
// shrunk, freed in hipdnn_ep_state_cleanup, shared by all attention layers
// because the stream is serialised.
void *hipdnn_ep_state_get_paged_attention_scratch(RuntimeState *state);
void *hipdnn_ep_state_get_paged_attention_info_host(RuntimeState *state);
void *hipdnn_ep_state_get_paged_attention_info_device(RuntimeState *state);
int hipdnn_ep_state_ensure_paged_attention_scratch(RuntimeState *state,
                                                   size_t needed_size);

// Per-session gate buffer for wrap_matmul_nbits_hc_pre_mix's unfused path
// (same never-shrink policy as la_scratch, freed in hipdnn_ep_state_cleanup).
void *hipdnn_ep_state_get_hc_gate_scratch(RuntimeState *state);
int hipdnn_ep_state_ensure_hc_gate_scratch(RuntimeState *state,
                                           size_t needed_size);

// Per-op state slots (see docs/design/op-state-slots-design.md). The generated
// @hipdnn_ep_op_states_init_fn (built by --generate-op-state-init) calls
// _alloc once, then per stateful op calls its construct symbol; each construct
// stores its built state via hipdnn_ep_op_state_set (plain C++, declared in
// op_state.h, since it is bitcode-internal -- never called by generated IR).
// _get (also in op_state.h) reaches a slot from an op's runtime entry. Cleanup
// walks the array via each object's deletor.
bool hipdnn_ep_op_states_alloc(RuntimeState *state, int64_t n);

// Device-side runtime error flag (set by kernels or host wrappers, observed
// after the graph by inference_compute). Intended for operators that detect
// runtime-invalid inputs (e.g. Range delta==0, ArgMax of an empty axis) and
// need to propagate an error code back through main_graph. Generated graphs
// now handle wrap_* return values; host wrappers keep setting this flag so
// artifacts compiled before that change still report failures.
void *hipdnn_ep_state_get_error_flag_device_ptr(RuntimeState *state);
int hipdnn_ep_state_reset_error_flag(RuntimeState *state);
int hipdnn_ep_state_set_error_flag(RuntimeState *state, int code);
int hipdnn_ep_state_read_and_clear_error_flag(RuntimeState *state);
// Mark the start of a new Compute() call. Invalidates per-forward-pass
// runtime caches -- today: the GQA seqlens_k cache (see
// runtime_state_internal.h for the canonical list).
//
// Contract: the EP-side caller must invoke this exactly once at the top
// of every MlirCustomOp::Compute(), before any input marshaling. The
// pairing with Compute() is what defines "forward pass" for cache
// invalidation purposes.
//
// Cost: writes a small number of fields on RuntimeState (no allocation,
// no GPU work). Safe to call unconditionally on the hot path.
//
// Backwards compatibility: model.dlls predating this export are loaded
// with a null cached function pointer on the EP side and the call is
// silently skipped. Such DLLs MUST run with HIPDNN_EP_GQA_CACHE_SEQLENS=0;
// otherwise stale seqlens_k values from the previous forward pass would
// silently corrupt decode output from token 2 onward. The mismatch is
// detected at session creation by InferenceState::create() and produces
// a LOG(WARNING) containing the substring "GQA seqlens_k cache is
// enabled ... but the loaded model.dll does not export
// hipdnn_ep_runtime_begin_compute" -- greppable across logs and code.
void hipdnn_ep_runtime_begin_compute(RuntimeState *state);

int hipdnn_ep_state_defer_completion(RuntimeState *state);
int hipdnn_ep_state_finish_completion(RuntimeState *state);

// Resolve and print the per-op profile table (HIPDNN_EP_PERF).
//
// Contract: the EP must invoke this AFTER the Compute() wall-clock window
// has closed. The resolve (one hipEventElapsedTime per profiled op + map
// aggregation + fprintf) used to run inside hipdnn_ep_stream_sync on the
// hot path, where its cost inflated the very [PERF SUMMARY] numbers the
// table explains. A no-op (single null check) when perf is disabled, so it
// is safe to call unconditionally.
//
// Backwards compatibility: same as hipdnn_ep_runtime_begin_compute -- a
// model.dll predating this export resolves to a null pointer EP-side and the
// call is skipped (inference unaffected; the per-op block just won't print).
void hipdnn_ep_runtime_flush_op_profile(RuntimeState *state);

// Record an outer (whole-scope) CPU timing sample into the per-op profile
// table (HIPDNN_EP_PERF). Called by the EP from MlirCustomOp::Compute AFTER
// inference_compute returns (so it survives the per-inference op_profile_reset
// that happens during input marshaling) and BEFORE
// hipdnn_ep_runtime_flush_op_profile resolves the table.
//
// `cpu_ms` MUST be a std::chrono::steady_clock measurement (the same clock the
// per-op `cpu (ms)` column uses) and `cpu_start_us` the absolute steady_clock
// microseconds at which the scope began (same axis as the chrome-trace CPU
// track). The intent is bubble detection: this records a CPU-only table row AND
// an enclosing chrome-trace span so the per-op spans nest inside it -- the
// uncovered width is the CPU time not attributed to any wrapper (marshaling,
// launch/dispatch overhead, inter-op gaps, fence). Do NOT feed a hipEvent-
// derived (GPU-timer) value here -- that clock is distinct from steady_clock,
// so mixing them would conflate async offset and clock skew with the bubble.
//
// Backwards compatibility: same contract as hipdnn_ep_runtime_flush_op_profile
// -- a model.dll predating this export resolves to a null pointer EP-side and
// the call is skipped. No-op (single null check) when perf is disabled, so it
// is safe to call unconditionally.
void hipdnn_ep_runtime_add_cpu_profile(RuntimeState *state, const char *name,
                                       double cpu_start_us, double cpu_ms);

// No-op unless HIPDNN_EP_DEBUG=1; does not allocate.
void hipdnn_ep_log_device_memory(RuntimeState *state);

// Initialize memory pool in runtime state
// Called by generated inference_init after creating RuntimeState
// Parameters:
//   state: Runtime state to initialize pool in
//   pool_size: Total size of memory pool in bytes
//   buffer_offsets: Array of offsets for each buffer
//   num_buffers: Number of buffers
// Returns: 0=success, non-zero=error
int hipdnn_ep_pool_init(RuntimeState *state, size_t pool_size,
                        const size_t *buffer_offsets, size_t num_buffers);

//===----------------------------------------------------------------------===//
// Inference API Types (for generated interface)
//===----------------------------------------------------------------------===//

// Memory placement of a tensor's `data` pointer. Values are 1:1 with ORT's
// OrtMemoryInfoDeviceType (onnxruntime_c_api.h) so MlirCustomOp can write
// the ORT value straight into tensor_t.memory_type with no remapping.
//
// Today the runtime only special-cases TENSOR_MEMORY_GPU (alias path,
// avoids the per-inference H2D / D2H copy on AMD APU iGPU mapped-pinned
// memory). CPU / FPGA / NPU all fall through to the legacy host H2D / D2H
// path, preserving existing behaviour for hip-test, hip-onnx-runner,
// and any other host-input caller.
//
// Must match the matching enum in
// `backend-mlir-compiler/custom-op-mlir/src/custom_op_mlir.hpp`.
enum {
  TENSOR_MEMORY_CPU = 0, // == OrtMemoryInfoDeviceType_CPU
  TENSOR_MEMORY_GPU = 1, // == OrtMemoryInfoDeviceType_GPU  (alias path; only
                         // mode optimized today)
  TENSOR_MEMORY_FPGA =
      2, // == OrtMemoryInfoDeviceType_FPGA (treated as host today)
  TENSOR_MEMORY_NPU =
      3, // == OrtMemoryInfoDeviceType_NPU  (treated as host today)
};

// Represents a tensor with data pointer and shape information.
//
// Memory ownership: caller-owned. `memory_type` selects the data pointer's
// placement (see the enum above) and tells the runtime whether to copy
// H2D/D2H or alias the caller's GPU-accessible buffer.
//
// tensor_t is the wire-protocol ABI between three components that are
// intentionally kept decoupled (compiler-emitted bitcode, EP runtime,
// hip-test harness), so we re-declare it here instead of sharing a
// header. The static_assert block below catches any layout drift at
// compile time. Sibling copies live at:
//   * `backend-mlir-compiler/custom-op-mlir/src/custom_op_mlir.hpp` (compiler)
//   * `tools/hip-test/hip-test.cpp`                           (test
//   driver)
typedef struct {
  void *data;          // Data pointer (host or GPU-accessible per memory_type)
  int64_t *shape;      // Array of dimension sizes
  size_t rank;         // Number of dimensions
  size_t element_size; // Bytes per element (e.g. 4=float32, 2=float16, 8=int64)
  int memory_type;     // One of TENSOR_MEMORY_CPU / _GPU / _FPGA / _NPU
} tensor_t;

// Compile-time guard for the wire-protocol ABI described above. The same
// three asserts live in each of the three sibling headers; if you reorder
// / add / remove a field in one copy and forget to mirror it in the others,
// at least one of them fails to build. Per-field offsets (not raw sizeof)
// because trailing padding after `memory_type` is compiler-defined and not
// part of what the JITted per-model code actually reads.
static_assert(offsetof(tensor_t, data) == 0,
              "tensor_t.data must remain the first field");
static_assert(offsetof(tensor_t, shape) == sizeof(void *),
              "tensor_t.shape moved -- update all three tensor_t copies");
static_assert(offsetof(tensor_t, memory_type) ==
                  offsetof(tensor_t, element_size) + sizeof(size_t),
              "tensor_t.memory_type moved -- update all three tensor_t "
              "copies");

// Represents a span of tensors (inputs or outputs)
typedef struct {
  tensor_t *data; // Array of tensors
  size_t count;   // Number of tensors
} span_t;

// Represents a prepared tensor with GPU buffer and metadata
// Used internally by tensor preparation helpers
typedef struct {
  void *gpu_ptr;      // GPU memory (allocated, from pool, or aliased)
  void *host_ptr;     // Host memory (from tensor_t.data)
  int64_t *shape_ptr; // Shape array (from tensor_t.shape) for memref building
  size_t rank;        // Tensor rank (for validation)
  size_t size_bytes;  // Buffer size
  bool is_pooled;     // Internal: true if from pool, false if allocated
  // Internal: true if gpu_ptr aliases caller's GPU-accessible memory
  // (tensor_t.memory_type == TENSOR_MEMORY_GPU). When set, free_input skips
  // pool_release/hipFree because the memory is owned by the caller, not by us.
  bool is_aliased;
} TensorBuffer;

//===----------------------------------------------------------------------===//
// Constant Access (used by generated inference code)
//===----------------------------------------------------------------------===//

// Get GPU pointer for constant at index
// Returns: GPU pointer (NULL if index out of range or state invalid)
// Ownership: Caller does NOT own pointer (freed in state_cleanup)
void *hipdnn_ep_constant_get(RuntimeState *state, int64_t index);

//===----------------------------------------------------------------------===//
// Tensor Preparation Helpers (allocation-strategy agnostic)
//===----------------------------------------------------------------------===//
//
// These helpers abstract tensor preparation logic (parsing, validation,
// GPU allocation, H2D/D2H transfer) from the generated code.
//
// Design principle: The runtime handles allocation strategy internally.
// Generated code is allocation-strategy agnostic.
//
// Element size: Read from tensor_t.element_size, set by the EP caller.
//===----------------------------------------------------------------------===//

// Prepare input tensor: parse, validate, get/allocate GPU buffer, H2D transfer
//
// Parameters:
//   state: Runtime state (provides stream, may contain pre-allocated buffers)
//   inputs: Span of input tensors
//   index: Which tensor to prepare (0-based)
//   expected_rank: Compile-time known rank (from module metadata)
//   out_buffer: Output TensorBuffer to populate
int hipdnn_ep_tensor_prepare_input(RuntimeState *state, span_t *inputs,
                                   size_t index, size_t expected_rank,
                                   TensorBuffer *out_buffer);

// Release input tensor buffer (no D2H transfer needed)
//
// Parameters:
//   state: Runtime state
//   buffer: TensorBuffer from prepare_input
void hipdnn_ep_tensor_free_input(RuntimeState *state, TensorBuffer *buffer);

// Synchronize the GPU stream and print PERF/profile timing (if enabled).
// Called by generated code after compute, before free_input.
int hipdnn_ep_stream_sync(RuntimeState *state);

// Host temporaries in generated graphs with early exits. The caller owns a
// null-initialized head slot; free accepts only pointers from this allocator.
void *hipdnn_ep_graph_host_alloc(void **head, size_t bytes);
void hipdnn_ep_graph_host_free(void *ptr);
// Drain work that may still use the host buffers, then clear the list.
void hipdnn_ep_graph_host_cleanup(RuntimeState *state, void **head);

// Per-operator profiling state accessor (OpProfileState*, gated on
// HIPDNN_EP_PERF)
void *hipdnn_ep_state_get_op_profile(RuntimeState *state);

// Session-scoped copy from init config. nullptr if state/key is null or the
// key is absent. Owned by RuntimeState; invalid after hipdnn_ep_state_cleanup.
const char *hipdnn_ep_runtime_get_provider_option(RuntimeState *state,
                                                  const char *key);

// NOTE: the GQA GEMM descriptor cache (GqaGemmCache) formerly lived in
// RuntimeState::gqa_gemm_cache with a hipdnn_ep_gqa_gemm_cache_destroy teardown
// shim here. It is now per-instance: each gqa instance owns one in its GqaState
// op-state slot, so concurrent sessions (and distinct GQA layers) no longer
// share it. See docs/design/op-state-slots-design.md.

// NOTE: the MultiHeadAttention GEMM descriptor cache (MhaGemmCache) formerly
// lived in RuntimeState::mha_gemm_cache with a hipdnn_ep_mha_gemm_cache_destroy
// teardown shim here. It is now per-instance: each multi_head_attention
// instance owns one in its MhaState op-state slot. See
// docs/design/op-state-slots-design.md.

// NOTE: the CausalConvWithState descriptor/algo cache (CausalConvCache)
// formerly lived in RuntimeState::causal_conv_cache with a
// hipdnn_ep_causal_conv_cache_destroy teardown shim here, then moved to a
// per-instance CausalConvState op-state slot. It is now gone outright: the op
// runs entirely on custom kernels and has no MIOpen descriptors to cache.
// See docs/design/op-state-slots-design.md.

// Asym zero_points unpack cache lifecycle (qmoe-owned RuntimeState cache;
// matmul_nbits keeps a per-instance cache in its op-state slot).
void hipdnn_ep_zp_unpack_cache_destroy(void *cache);

// TensorBuffer Field Accessors (Opaque Pattern)
//===----------------------------------------------------------------------===//
//
// These accessors allow generated code to extract fields from TensorBuffer
// without knowing its internal layout. This maintains abstraction and allows
// the struct definition to evolve without breaking generated code.
//
// Design: TensorBuffer is opaque to generated MLIR code, accessed only via
// these functions (same pattern as RuntimeState accessors above).
//===----------------------------------------------------------------------===//

// Get GPU pointer from TensorBuffer
// Returns: GPU memory pointer (NULL on error)
void *hipdnn_ep_tensor_buffer_get_gpu_ptr(TensorBuffer *buffer);

// Get host pointer from TensorBuffer
// Returns: Host memory pointer (NULL on error)
void *hipdnn_ep_tensor_buffer_get_host_ptr(TensorBuffer *buffer);

// Get shape array pointer from TensorBuffer
// Returns: Pointer to int64_t shape array (NULL on error)
int64_t *hipdnn_ep_tensor_buffer_get_shape_ptr(TensorBuffer *buffer);

// Get rank from TensorBuffer
// Returns: Tensor rank (number of dimensions)
size_t hipdnn_ep_tensor_buffer_get_rank(TensorBuffer *buffer);

// Get buffer size in bytes from TensorBuffer
// Returns: Size in bytes
size_t hipdnn_ep_tensor_buffer_get_size_bytes(TensorBuffer *buffer);

//===----------------------------------------------------------------------===//
// Memory Operations
//===----------------------------------------------------------------------===//

// GPU D2D memcpy (hipMemcpyAsync); called from generated LLVM IR.
// Follows opaque RuntimeState pattern - extracts stream internally
//
// Parameters:
//   state: Runtime state (provides GPU stream)
//   dst_ptr: Destination GPU buffer pointer
//   src_ptr: Source GPU buffer pointer
//   size_bytes: Number of bytes to copy
//
// Return codes:
//   0 = success
//   -1 = copy failed
int wrap_hipMemcpyAsync(RuntimeState *state, void *dst_ptr, const void *src_ptr,
                        size_t size_bytes);

/// 2D pitched device copy (e.g. strided memref → dense output). Width is in
/// bytes; pitches are row pitches (hipMemcpy2DAsync semantics).
int wrap_hipMemcpy2DAsync(RuntimeState *state, void *dst_ptr, size_t dst_pitch,
                          const void *src_ptr, size_t src_pitch, size_t width,
                          size_t height);

/// Parallel strided D2D copy via a single kernel launch (element units). Fast
/// path for a pitched copy with very thin rows, where hipMemcpy2DAsync
/// degenerates into one micro-transfer per row. `height` rows, each copying
/// `row_elems` contiguous elements; outer strides are `*_pitch_elems`
/// (elements). Falls back to hipMemcpy2DAsync internally on kernel failure.
int wrap_strided_copy(RuntimeState *state, void *dst_ptr, const void *src_ptr,
                      int64_t elem_bytes, int64_t height,
                      int64_t src_pitch_elems, int64_t dst_pitch_elems,
                      int64_t row_elems);

/// N-D strided D2D copy in one kernel launch (element units). `sizes`,
/// `src_strides` and `dst_strides` are host arrays of `rank` entries. Source
/// strides may be negative: `src_ptr` then addresses the element with every
/// index 0, which is how hip.reverse reads its input backwards. Backs
/// hip.reverse.
int wrap_strided_copy_nd(RuntimeState *state, void *dst_ptr,
                         const void *src_ptr, int64_t elem_bytes, int64_t rank,
                         const int64_t *sizes, const int64_t *src_strides,
                         const int64_t *dst_strides);

/// Concat of `num_inputs` contiguous device buffers in one kernel launch.
/// The output and every input are viewed as [outer, width]: input i has row
/// width `src_widths[i]` elements, and the output row is the inputs' rows side
/// by side. `src_ptrs` and `src_widths` are host arrays. Backs hip.concat.
int wrap_concat(RuntimeState *state, void *dst_ptr, int64_t num_inputs,
                void *const *src_ptrs, const int64_t *src_widths, int64_t outer,
                int64_t elem_bytes);

// Forward convolution via the custom HIP kernel (hip_conv). Arbitrary stride,
// dilation, group and asymmetric padding over 1D / 2D / 3D spatial ranks, with
// the per-channel bias fused into the accumulator instead of costing a second
// pass over the output.
//
// `spatial_rank` selects how many of the per-axis slots (in_*, out_*, k*, s*,
// p*, dil*) are read; unused slots must be 1 (extent/kernel/stride/dilation) or
// 0 (pad). Only pad_begin is passed: pad positions are never read, so the
// trailing pad affects nothing beyond the output extent, which out_* already
// carries.
//
// `op_state_slot` is accepted for ABI stability and ignored -- unlike the
// MIOpen path this replaced, the kernel needs no cached solution or workspace.
//
// data_type: HIPDNN_EP_DATATYPE_* (FLOAT, HALF, BFLOAT16), applied uniformly to
// input / weights / bias / output.
int wrap_conv(RuntimeState *state, int32_t op_state_slot, const void *input,
              const void *weights, const void *bias, void *output,
              int64_t data_type, int64_t spatial_rank, int64_t N, int64_t Cin,
              int64_t Cout, int64_t in0, int64_t in1, int64_t in2, int64_t out0,
              int64_t out1, int64_t out2, int64_t k0, int64_t k1, int64_t k2,
              int64_t s0, int64_t s1, int64_t s2, int64_t p0, int64_t p1,
              int64_t p2, int64_t dil0, int64_t dil1, int64_t dil2,
              int64_t group);

// Transposed convolution (deconvolution) wrapper. Runs on the in-tree
// hip_conv_transpose kernel, so neither convolution direction calls MIOpen.
// Follows the opaque RuntimeState pattern - extracts the stream internally.
// Weight layout is ONNX ConvTranspose's [C, M/group, kH, kW] (input channels
// first); M/group is derived from output_c and group inside the wrapper.
int wrap_conv_transpose(
    RuntimeState *state,   // RuntimeState (opaque)
    int32_t op_state_slot, // Op state slot
    const void *input,     // Input tensor GPU pointer [N, C, H, W]
    int64_t input_n,       // Input batch size
    int64_t input_c,       // Input channels (C)
    int64_t input_h,       // Input height
    int64_t input_w,       // Input width
    const void *weights,   // Weights GPU pointer [C, M/group, kH, kW]
    const void *bias,      // Bias GPU pointer (nullable) [M]
    void *output,       // Output tensor GPU pointer (in-place) [N, M, H', W']
    int64_t output_c,   // Output channels (M)
    int64_t output_h,   // Output height
    int64_t output_w,   // Output width
    int64_t kernel_h,   // Kernel height
    int64_t kernel_w,   // Kernel width
    int64_t stride_h,   // Stride height
    int64_t stride_w,   // Stride width
    int64_t pad_top,    // Padding top
    int64_t pad_left,   // Padding left
    int64_t pad_bottom, // Padding bottom
    int64_t pad_right,  // Padding right
    int64_t dilation_h, // Dilation height
    int64_t dilation_w, // Dilation width
    int64_t output_padding_h, // Output padding height (ONNX "adjs")
    int64_t output_padding_w, // Output padding width
    int64_t group,            // Number of groups
    int64_t data_type);       // HIPDNN_EP_DATATYPE_* element type

//===----------------------------------------------------------------------===//
// Dense matrix operations
//===----------------------------------------------------------------------===//

// Historical column-major fp32 ABI, now dispatched to custom hip_gemm.
int wrap_hipblasLtGemm(void *handle, // Reserved; ignored by custom GEMM
                       void *stream, // HIP stream
                       int64_t m, int64_t n, int64_t k,
                       const void *alpha, // Scalar alpha
                       const void *A,     // Matrix A GPU pointer
                       const void *B,     // Matrix B GPU pointer
                       const void *beta,  // Scalar beta
                       void *C);          // Matrix C GPU pointer (in/out)

// MatMul operation wrapper (batched matrix multiplication)
// Called by generated IR for onnx.MatMul lowering
// Computes output = A @ B for each batch
// A: [batch_count x M x K], B: [K x N] (broadcast) or [batch_count x K x N]
// output: [batch_count x M x N]
//
// The historical symbol now calls custom hip_gemm. `b_batch_stride` is the
// per-batch advance through B, in elements, when batch_count > 1. It MUST be:
//   * 0   when B is a broadcast weight — one matrix reused across all
//         batches. Includes both rank-2 `[K, N]` and rank-N
//         `[1, ..., 1, K, N]` (any leading-dim product == 1).
//   * K*N when B is per-batch — leading-dim product > 1, so the buffer
//         actually holds multiple `[K, N]` matrices laid out contiguously.
// Mis-setting this to K*N for a broadcast B causes the wrapper to step K*N
// elements past the end of the weight buffer on every batch beyond the
// first, reading uninitialised memory into the GEMM and producing wrong
// (often NaN) outputs for batch > 0. For batch_count == 1 the value is
// ignored. Always pass an exact stride; the compiler computes 0 vs K*N
// at compile time when B's leading dims are static, else at runtime.
int wrap_hipblasLtMatmul(
    RuntimeState *state,
    int op_state_slot,      // Retained per-instance slot ABI
    const void *A,          // Matrix A GPU pointer
    const void *B,          // Matrix B GPU pointer
    void *output,           // Output GPU pointer
    int64_t M,              // Rows of A (per batch)
    int64_t N,              // Columns of B
    int64_t K,              // Columns of A / Rows of B
    int64_t batch_count,    // Number of batches
    int64_t data_type,      // HIPDNN_EP_DATATYPE_* of A, B and output
    int64_t b_batch_stride, // 0 = broadcast (any rank); K*N = per-batch
    int64_t transA,         // 1 = swap A's last two dims before multiply
    int64_t transB);        // 1 = swap B's last two dims before multiply

// General ONNX MatMul leading-axis broadcast. Dimension arrays live on the
// host; each stored matrix is contiguous. The host map supports every rank
// representable by the compiler and checked 64-bit extents.
// `elem_kind` here and in the typed entries below is the dense GEMM element
// kind (2=f16, 4=f32, 8=f64, -2=bf16), not a HIPDNN_EP_DATATYPE_* value.
int wrap_matmul_broadcast(RuntimeState *state, int op_state_slot, const void *A,
                          const void *B, void *output, int64_t M, int64_t N,
                          int64_t K, int64_t elem_kind, int64_t transA,
                          int64_t transB, int64_t a_batch_rank,
                          const int64_t *a_batch_dims, int64_t b_batch_rank,
                          const int64_t *b_batch_dims);

// Typed dense entries retain equal input dtypes and permit f16/bf16 to f32.
// Uniform callers retain the historical signatures above.
int wrap_matmul_typed(RuntimeState *state, int op_state_slot, const void *A,
                      const void *B, void *output, int64_t M, int64_t N,
                      int64_t K, int64_t batch_count, int64_t elem_kind,
                      int64_t b_batch_stride, int64_t transA, int64_t transB,
                      int64_t output_code);
int wrap_matmul_broadcast_typed(
    RuntimeState *state, int op_state_slot, const void *A, const void *B,
    void *output, int64_t M, int64_t N, int64_t K, int64_t elem_kind,
    int64_t transA, int64_t transB, int64_t a_batch_rank,
    const int64_t *a_batch_dims, int64_t b_batch_rank,
    const int64_t *b_batch_dims, int64_t output_code);

// Int32 matmul. hipBLASLt has no int32 GEMM, and feeding i32 bits to the f32
// entry point reads them as floats. Neither operand is transposed. The kernel
// accumulates in int64 and wraps to int32. b_batch_stride is 0 when B is one
// matrix shared by every batch, and K*N when B holds one matrix per batch.
int wrap_matmul_i32(RuntimeState *state, const void *A, const void *B,
                    void *output, int64_t M, int64_t N, int64_t K,
                    int64_t batch_count, int64_t b_batch_stride);

// RocMLIR dispatch wrapper (hip.rocmlir). Launches a pre-compiled GPU kernel
// embedded (as an ELF/HSACO blob) in `kernel_binary` at compile time. The
// generated IR stages the operand data pointers (inputs first, then output)
// into `kernargs` (a contiguous array of `size` bytes = num_args *
// sizeof(void*)) and passes the module's launch geometry from the compiled
// perfConfig.
//   kernel_binary : embedded GPU binary blob (module image)
//   func_name     : NUL-terminated kernel symbol to launch
//   block_size    : threads per block
//   grid_size     : blocks per grid
//   kernargs      : packed array of kernel-argument pointers
//   size          : byte size of kernargs
int wrap_rocmlir(RuntimeState *state, const char *kernel_binary,
                 char *func_name, int64_t block_size, int64_t grid_size,
                 void *kernargs, size_t size);

// Winograd F(2x2, 3x3) conv dispatch (hip.winograd_conv). The conv kernels
// are compiled ahead of time into custom_kernels_<arch> with the shape as
// arguments; the compiler picks the instance (configuration). This entry
// builds the filter store from `weights` once per op state, then launches
// that instance (hip_winograd_f23_conv_f16). `input` must point into a
// runtime memory pool: the kernel reads up to 16 bytes before and after it.
//   N, C, H, W, K : input [N, C, H, W], output [N, K, H, W]
//   waves, fold_at_end, full_transform: the configuration; full_transform
//                   1 = the kernel reads the raw filter g, 0 = T = G g
//   act, alpha    : act != 0 applies max(s, s * alpha) after the bias
//                   (alpha 0 = ReLU)
//   residual      : null, or [N, K, H, W] like the output, read only:
//                   output = post_act(act(conv + bias) * post_scale +
//                   residual), post_act max(t, t * post_alpha) when
//                   post_act != 0 (ignored without a residual)
//   shape_class   : 1 = allow the instance built for the shape's class
int wrap_winograd_conv(RuntimeState *state, int32_t op_state_slot,
                       const void *input, const void *weights, const void *bias,
                       const void *residual, void *output, int64_t N, int64_t C,
                       int64_t H, int64_t W, int64_t K, int64_t waves,
                       int64_t fold_at_end, int64_t full_transform, int64_t act,
                       double alpha, double post_scale, int64_t post_act,
                       double post_alpha, int64_t shape_class);

// Fills `count` elements of `element_bytes` (1, 2 or 4) at `buffer` with the
// low bits of `pattern`, on the state's stream. The generated IR calls it
// before wrap_rocmlir for each kernel argument that rocMLIR marks
// `rock.prefill`, such as the output of a split-K kernel, which the kernel
// accumulates into.
int wrap_rocmlir_prefill(RuntimeState *state, void *buffer, int64_t count,
                         int64_t element_bytes, uint64_t pattern);

// GroupQueryAttention operation wrapper (Full MS spec)
// Called by generated IR for onnx.Custom(GroupQueryAttention) lowering
// GQA runtime wrapper following the complete Microsoft ONNX Runtime
// specification (14 inputs + 12 attributes).  Supports separate Q/K/V and
// packed QKV paths, optional RoPE, KV cache management, local window
// attention (local_window_size), and smooth softmax (head_sink /
// smooth_softmax).
int wrap_group_query_attention_host_length(
    RuntimeState *state,
    int op_state_slot, // per-instance op-state slot (GEMM descriptor cache)
    // Inputs 1-7 (core GQA)
    void *query, void *key, void *value, void *past_key, void *past_value,
    void *seqlens_k, void *total_seq_len,
    // Inputs 8-10 (RoPE)
    void *cos_cache, void *sin_cache, void *position_ids,
    // Inputs 11-14 (advanced features)
    void *attention_bias, void *head_sink, void *k_scale, void *v_scale,
    // Outputs
    void *output, void *present_key, void *present_value, void *output_qk,
    // Attributes (14)
    int64_t num_heads, int64_t kv_num_heads, float scale, int64_t do_rotary,
    int64_t rotary_interleaved,
    // Rotated width: twice the cos/sin cache width, 0 without cos/sin. Dims
    // [rotary_dim, head_dim) pass through unrotated (partial rotary).
    int64_t rotary_dim, float softcap, int64_t local_window_size,
    int64_t smooth_softmax, int64_t qk_output, int64_t k_quant_type,
    int64_t v_quant_type, int64_t kv_cache_bit_width,
    // Whisper bidirectional-attention flag: when non-zero, the causal mask
    // step is skipped. Default 0 preserves Llama / gpt-oss behaviour.
    int32_t no_causal,
    // Shape values (6)
    int64_t batch_size, int64_t seq_len_q, int64_t seq_len_kv,
    int64_t past_buf_seq, int64_t head_dim, int64_t element_size_bytes,
    int64_t attn_bias_batch, int64_t attn_bias_num_heads,
    // Layout of the key/value operands: 0 = rank-3 BSHD [B, S, G*d] (the
    // onnx.Attention and GroupQueryAttention lowerings), 1 = rank-4 BNSD
    // [B, G, S, d] (the MultiHeadAttention cross-attn lowering, which forwards
    // the encoder KV untouched). Only consulted on the bidirectional no-past
    // path, where key/value are the full Skv-length KV and must be staged into
    // the BNSD present cache: BSHD and BNSD coincide only at G == 1, so the
    // layout cannot be inferred from the shapes.
    int64_t kv_bnsd,
    // Sequence length of the key/value operands (seq_len_q for packed QKV).
    // 0 with a causal past cache means the call appends nothing and attends
    // over past_key/past_value only (a layer sharing another layer's cache).
    int64_t seq_len_new_kv,
    // When has_host_length is 1, the compiler proves that host_length_value
    // equals seqlens_k[0] for batch one, including the valid -1 sentinel.
    // Otherwise the value is ignored and the runtime reads seqlens_k.
    int32_t has_host_length, int32_t host_length_value,
    // hip.gqa key_bias: fp16 [key_bias_batch (1 or batch), key_bias_len] bias
    // per key, added to every query row's scores on top of the causal and
    // window masks; null when absent. key_bias_len must cover seq_len_kv.
    void *key_bias, int64_t key_bias_batch, int64_t key_bias_len);

// Physical-width ABI with compiler-proven FP16 tensor types and the same
// optional host-length contract as dense GQA.
int wrap_group_query_attention_v5(
    RuntimeState *state, int op_state_slot,
    // Inputs 1-7 (core GQA)
    void *query, void *key, void *value, void *past_key, void *past_value,
    void *seqlens_k, void *total_seq_len,
    // Inputs 8-10 (RoPE)
    void *cos_cache, void *sin_cache, void *position_ids,
    // Inputs 11-14 (advanced features)
    void *attention_bias, void *head_sink, void *k_scale, void *v_scale,
    // Outputs
    void *output, void *present_key, void *present_value, void *output_qk,
    // Attributes (14)
    int64_t num_heads, int64_t kv_num_heads, float scale, int64_t do_rotary,
    int64_t rotary_interleaved, int64_t rotary_dim, float softcap,
    int64_t local_window_size, int64_t smooth_softmax, int64_t qk_output,
    int64_t k_quant_type, int64_t v_quant_type, int64_t kv_cache_bit_width,
    int32_t no_causal,
    // Shape values (6)
    int64_t batch_size, int64_t seq_len_q, int64_t seq_len_kv,
    int64_t past_buf_seq, int64_t head_dim, int64_t element_size_bytes,
    int64_t attn_bias_batch, int64_t attn_bias_num_heads, int64_t kv_bnsd,
    int64_t seq_len_new_kv, int32_t has_host_length, int32_t host_length_value,
    void *key_bias, int64_t key_bias_batch, int64_t key_bias_len,
    int64_t past_key_width, int64_t past_value_width, int64_t present_key_width,
    int64_t present_value_width, int32_t fp16_tensors);

// hip.mla_attention: causal attention over a latent (MLA) cache
// [B, 1, cache_seq, kv_lora_rank + qk_rope_dim]. k_b/v_b are fp16
// [kv_lora_rank, num_heads * dim] when block_size == 0, else int4 MatMulNBits
// [num_heads * dim, kv_lora_rank / block_size, block_size / 2] with fp16
// scales. kv_seqlen (nullable, int64 [B]) is the number of valid rows of a
// cache buffer; without it all cache_seq rows are valid. shape_mismatch is
// nonzero when a runtime dim of cache, output or kv_seqlen disagrees with
// the query or the geometry; the call then fails.
int wrap_mla_attention(RuntimeState *state, int op_state_slot, void *query,
                       void *cache, void *k_b, void *v_b, void *k_b_scales,
                       void *v_b_scales, void *kv_seqlen, void *output,
                       int64_t num_heads, int64_t kv_lora_rank,
                       int64_t qk_nope_dim, int64_t qk_rope_dim, int64_t v_dim,
                       float scale, int64_t block_size, int64_t batch,
                       int64_t seq_len_q, int64_t cache_seq,
                       int64_t shape_mismatch);

// hip.gqa_cached: causal fp16 attention of query [B, seq_len_q,
// num_heads * key_dim] over BNSH key [B, kv_num_heads, kv_rows, key_dim] and
// value [B, kv_num_heads, kv_rows, value_dim] into output [B, seq_len_q,
// num_heads * value_dim]. kv_seqlen (nullable, int64 [B]) is the number of
// valid rows; without it all kv_rows rows are valid. The op-state slot holds
// a GqaState, the descriptor cache of the decomposed path. shape_mismatch is
// nonzero when a runtime dim of key, value, output or kv_seqlen disagrees
// with the geometry above; the call then fails.
int wrap_gqa_cached(RuntimeState *state, int op_state_slot, void *query,
                    void *key, void *value, void *kv_seqlen, void *output,
                    int64_t num_heads, int64_t kv_num_heads, float scale,
                    int64_t batch, int64_t seq_len_q, int64_t kv_rows,
                    int64_t key_dim, int64_t value_dim, int64_t shape_mismatch);

int wrap_group_query_attention_ring_f16(
    RuntimeState *state, int op_state_slot,
    // Inputs 1-7 (core GQA)
    void *query, void *key, void *value, void *past_key, void *past_value,
    void *seqlens_k, void *total_seq_len,
    // Inputs 8-10 (RoPE)
    void *cos_cache, void *sin_cache, void *position_ids,
    // Inputs 11-14 (advanced features)
    void *attention_bias, void *head_sink, void *k_scale, void *v_scale,
    // Outputs
    void *output, void *present_key, void *present_value, void *output_qk,
    // Attributes (14)
    int64_t num_heads, int64_t kv_num_heads, float scale, int64_t do_rotary,
    int64_t rotary_interleaved, int64_t rotary_dim, float softcap,
    int64_t local_window_size, int64_t smooth_softmax, int64_t qk_output,
    int64_t k_quant_type, int64_t v_quant_type, int64_t kv_cache_bit_width,
    int32_t no_causal,
    // Shape values (6)
    int64_t batch_size, int64_t seq_len_q, int64_t seq_len_kv,
    int64_t past_buf_seq, int64_t head_dim, int64_t element_size_bytes,
    int64_t attn_bias_batch, int64_t attn_bias_num_heads, int64_t kv_bnsd,
    int64_t seq_len_new_kv, int32_t has_host_length, int32_t host_length_value,
    void *key_bias, int64_t key_bias_batch, int64_t key_bias_len);

// MultiHeadAttention operation wrapper (com.microsoft.MultiHeadAttention v1).
// Called by generated IR for onnx.Custom(MultiHeadAttention) lowering.
//
// Today this is a stub: the function only logs its parameters and throws a
// std::runtime_error indicating the op is not yet implemented. The full MS
// MultiHeadAttention spec covers 1-10 inputs (query, optional key/value,
// bias, key_padding_mask, attention_bias, past_key/value, past_seq_len,
// cache_indirection) and 1-4 outputs (output, optional present_key/value,
// qk). See lib/Conversion/OnnxToHip/MultiHeadAttentionConversion.cpp for
// the input layout the compiler emits.
//
// Optional pointer args: pass nullptr if the corresponding input/output is
// absent. Shape parameters describe the query layout the compiler observed:
//   query_rank      = 3 (standard [B, S, hidden]) or
//                     5 (packed QKV [B, S_kv, num_heads, 3, head_size])
//   query_hidden    = query.shape[2] when rank==3 (else 0)
//   head_size       = query.shape[-1] when rank==5 (else 0; runtime derives
//                                                   from hidden / num_heads)
//   seq_len_kv      = key.shape[1] when key is provided else 0
//                     (self-attention: == seq_len_q at runtime)
//   v_hidden        = value.shape[2] when value is provided else 0
//   key_padding_mask_rank / _dim0..2 = mask rank and shape[0..2] (extents past
//                     the rank are 0); all 0 when the mask is absent, rank -1
//                     when it is not int32
//   bias_len        = bias.shape[0] for a rank-1 bias of the query's element
//                     type, -1 for any other bias or an empty one, 0 when
//                     absent (an empty bias has a null pointer, so 0 alone
//                     cannot mean empty)
//   key_batch / key_hidden = key.shape[0] / key.shape[2] (0 without key)
//   value_batch / value_seq_len = value.shape[0] / value.shape[1] (0 without
//                     value)
//   output_batch / _seq_len / _hidden = output.shape[0..2]
//   row_ids_len / col_ids_len = lengths of the optional i64 id mask (query q
//                     keeps key k only when row_ids[q] == col_ids[k]; a length
//                     of 1 broadcasts); 0 with null ids when there is no mask
// The runtime rejects a key, value, output, mask or bias whose extents do not
// match the problem.
int wrap_multi_head_attention(
    RuntimeState *state,
    int op_state_slot, // per-instance op-state slot (GEMM descriptor cache)
    // Inputs 1-10 (10 pointers - some may be nullptr)
    void *query, void *key, void *value, void *bias, void *key_padding_mask,
    void *attention_bias, void *past_key, void *past_value,
    void *past_sequence_length, void *cache_indirection,
    // Optional id mask (both nullptr or both set)
    void *row_ids, void *col_ids,
    // Outputs 1-4 (last 3 may be nullptr)
    void *output, void *present_key, void *present_value, void *qk,
    // Attributes (4)
    int64_t num_heads, float mask_filter_value, float scale,
    int64_t unidirectional,
    // Shape info (22: batch, seq_q, seq_kv, query_hidden, v_hidden, head_size,
    //               query_rank, element_size_bytes, key_padding_mask rank and
    //               dims 0-2, bias_len, key batch and hidden, value batch and
    //               sequence, output dims 0-2, row_ids_len, col_ids_len)
    int64_t batch_size, int64_t seq_len_q, int64_t seq_len_kv,
    int64_t query_hidden, int64_t v_hidden, int64_t head_size,
    int64_t query_rank, int64_t element_size_bytes,
    int64_t key_padding_mask_rank, int64_t key_padding_mask_dim0,
    int64_t key_padding_mask_dim1, int64_t key_padding_mask_dim2,
    int64_t bias_len, int64_t key_batch, int64_t key_hidden,
    int64_t value_batch, int64_t value_seq_len, int64_t output_batch,
    int64_t output_seq_len, int64_t output_hidden, int64_t row_ids_len,
    int64_t col_ids_len);

// PagedAttention (com.microsoft), fp16 only. The caches are updated in
// key_cache_out / value_cache_out. An output that is the input buffer is
// updated in place; a distinct buffer receives a copy of its input cache
// first. scale == 0 means 1 / sqrt(head_size). The last five integers are
// batch, num_blocks, block_size, head_size, and block_table columns.
int wrap_paged_attention(RuntimeState *state, void *query, void *key,
                         void *value, void *key_cache, void *value_cache,
                         void *cumulative_sequence_length, void *past_seqlens,
                         void *block_table, void *cos_cache, void *sin_cache,
                         void *output, void *key_cache_out,
                         void *value_cache_out, int64_t num_heads,
                         int64_t kv_num_heads, int64_t do_rotary,
                         int64_t rotary_interleaved, int64_t local_window_size,
                         float scale, int64_t num_tokens, int64_t query_dim1,
                         int64_t element_size_bytes, int64_t batch,
                         int64_t num_blocks, int64_t block_size,
                         int64_t head_size, int64_t max_blocks);

// Generic element-wise tensor operation wrapper with per-operand 4D shapes.
// Computes output = op(lhs, rhs) element-wise via the custom HIP kernels
// (flat int kernels + hip_expand for int16/int32/int64, the native
// broadcasting kernel for float16/float32; see elementwise.cpp).
// Each operand is described by 4D shape (N, C, H, W): dims of 1 are
// broadcast against the corresponding larger dim.
//   tensor_op: HIPDNN_EP_TENSOR_OP_* constant (mul, add, min, max)
//   data_type: HIPDNN_EP_DATATYPE_* constant identifying the element type
int wrap_elementwise(RuntimeState *state, int op_state_slot, void *lhs,
                     void *rhs, void *output, int64_t lhs_n, int64_t lhs_c,
                     int64_t lhs_h, int64_t lhs_w, int64_t rhs_n, int64_t rhs_c,
                     int64_t rhs_h, int64_t rhs_w, int64_t out_n, int64_t out_c,
                     int64_t out_h, int64_t out_w, int64_t data_type,
                     int64_t tensor_op);

// N-D elementwise Add/Mul/Sub/Div with per-axis ONNX broadcasting. The op
// argument uses HIP_ELEMENTWISE_BINARY_* from hip/elementwise_abi.h.
int wrap_elementwise_nd(RuntimeState *state, int op_state_slot, void *lhs,
                        void *rhs, void *output, const int64_t *lhs_shape,
                        const int64_t *rhs_shape, const int64_t *out_shape,
                        int64_t rank, int64_t data_type, int64_t tensor_op);

// Element-wise subtraction with 4D ONNX broadcast (rank <= 4). Higher ranks
// use wrap_elementwise_nd with HIP_ELEMENTWISE_BINARY_SUB.
// Computes output = lhs - rhs; materialises broadcast via hip_expand when
// an operand shape differs from the output shape. Sub is not commutative --
// operands are never swapped.
int wrap_elementwise_sub(RuntimeState *state, void *lhs, void *rhs,
                         void *output, int64_t lhs_n, int64_t lhs_c,
                         int64_t lhs_h, int64_t lhs_w, int64_t rhs_n,
                         int64_t rhs_c, int64_t rhs_h, int64_t rhs_w,
                         int64_t out_n, int64_t out_c, int64_t out_h,
                         int64_t out_w, int64_t data_type);

// hip.reduce_product: the sum (mean 0) or the mean (mean 1) of lhs * rhs over
// `num_axes` adjacent axes of their broadcast shape, starting at
// `first_axis`. The operands broadcast under the NumPy rules; along the
// reduced axes each has the broadcast extents or extent 1 throughout. The
// output holds the other axes in order. data_type: FLOAT or HALF, the type of
// both operands and the output; the products are accumulated in fp32.
int wrap_reduce_product(RuntimeState *state, void *lhs, void *rhs, void *output,
                        const int64_t *lhs_shape, int64_t lhs_rank,
                        const int64_t *rhs_shape, int64_t rhs_rank,
                        int64_t first_axis, int64_t num_axes, int64_t mean,
                        int64_t data_type);

// FP16 alternating normalization of batch * sequence independent 4x4
// matrices. The input is the softmax result; the kernel first adds epsilon,
// then performs `iterations` ReduceSum/Add/Div rounds over axes 2 and 3.
int wrap_sinkhorn_norm(RuntimeState *state, void *input, void *output,
                       int64_t batch, int64_t sequence, int64_t epsilon_bits,
                       int64_t iterations);

// Quantized element-wise wrapper (NumPy-style multidirectional broadcasting,
// arbitrary rank). `kind` selects the operation (HIPDNN_EP_QELEMENTWISE_*).
//
// Each operand carries its own (shape, rank) pair: the shape array holds
// `rank` i64 dims in row-major order. Operand shapes are left-padded with 1s
// up to `out_rank`, and dims of 1 broadcast against the output dim.
//
// lhs/rhs/output are quantized buffers of `data_type`.
//
// The coefficients are folded by lowering and their meaning depends on `kind`,
// because a product of dequantized operands also multiplies their scales:
//   ADD: M_a = s_a / s_out, M_b = s_b / s_out
//   MUL: M_a = s_a * s_b / s_out, M_b unused (lowering passes 1.0f)
int wrap_qelementwise(RuntimeState *state, void *lhs, void *rhs, void *output,
                      int64_t kind, const int64_t *lhs_shape, int64_t lhs_rank,
                      const int64_t *rhs_shape, int64_t rhs_rank,
                      const int64_t *out_shape, int64_t out_rank,
                      int64_t data_type, float M_a, int64_t lhs_zp, float M_b,
                      int64_t rhs_zp, int64_t output_zp);

// Quantized batched matmul wrapper: the integer-domain form of the fused
// DequantizeLinear x2 -> MatMul -> QuantizeLinear chain.
//
//   A: [batch_count x M x K], B: [K x N] (broadcast when b_batch_stride == 0)
//      or [batch_count x K x N], Y: [batch_count x M x N], all row-major.
//
// With acc[m,n] = sum_k A[m,k]*B[k,n], rowA[m] = sum_k A[m,k] and
// colB[n] = sum_k B[k,n], all exact in int32:
//
//   Y = saturate(round(M_scale * (acc - B_zp*rowA - A_zp*colB + K*A_zp*B_zp))
//                + Y_zp)
//
// Per-column B at 4 bits admits a cheaper evaluation: subtracting the column's
// zero point while the nibble is widened costs nothing and drops the rowA and
// K*A_zp*B_zp terms, leaving
//
//   Bc[k,n] = B[k,n] - B_zero_points[n]
//   Y[m,n]  = saturate(round(AY_ratio * B_scales[n]
//                            * (sum_k A[m,k]*Bc[k,n]
//                               - A_zp * sum_k Bc[k,n])) + Y_zp)
//

int wrap_qmatmul(RuntimeState *state, const void *A, const void *B, void *Y,
                 const void *B_scales, const void *B_zero_points, int64_t M,
                 int64_t N, int64_t K, int64_t batch_count,
                 int64_t b_batch_stride, int64_t trans_a, int64_t trans_b,
                 int64_t a_data_type, int64_t b_data_type, int64_t y_data_type,
                 int64_t b_bits, float M_scale, float AY_ratio,
                 int64_t A_zero_point, int64_t B_zero_point,
                 int64_t Y_zero_point);

// Quantized Gemm wrapper: the integer-domain form of the fused
// DequantizeLinear x2 (or x3) -> Gemm -> QuantizeLinear chain. See
// QGemmLowering.cpp.
//
//   op(A): [M, K], op(B): [K, N], Y: [M, N], all row-major. trans_a / trans_b
//   swap the stored extents of the corresponding operand; M, N and K stay the
//   logical ones and Y is never transposed.
//
// With acc[m,n] = sum_k (A[m,k] - A_zp) * (B[k,n] - B_zp[n]):
//
//   Y = saturate(round(M_ab * B_scales[n] * acc + M_c * (C - C_zp)) + Y_zp)
//
// M_ab (= alpha*s_a*s_b/s_y) and M_c (= beta*s_c/s_y) are folded by lowering,
// so no scale is divided here. What cannot fold is a per-output-channel B:
// B_scales / B_zero_points are then device arrays of one value per N, and
// B_scale contributes its 1.0 identity to M_ab instead. The two are given
// together or not at all; when both are null the per-tensor B_zero_point and
// the already-folded B_scale apply.
//
// B and B_zero_points carry their LOGICAL element counts with an 8-bit element
// type; b_bits == 4 means each byte holds two values, low nibble first, and
// b_data_type's signedness decides how a nibble widens.
//
// a_data_type / y_data_type are 8- or 16-bit, for the same reason as
// wrap_qmatmul. C is nullable; when present it is 8-, 16- or 32-bit (an ONNX
// quantizer emits a Gemm bias as int32 at s_c = s_a * s_b) and is
// unidirectionally broadcast to [M, N] from [c_dim0, c_dim1], the shape
// normalized by lowering the same way wrap_gemm's is. c_data_type and the
// c_dim pair are meaningful only when C is non-null.
int wrap_qgemm(RuntimeState *state, const void *A, const void *B, const void *C,
               const void *B_scales, const void *B_zero_points, void *Y,
               int64_t M, int64_t N, int64_t K, int64_t trans_a,
               int64_t trans_b, int64_t a_data_type, int64_t b_data_type,
               int64_t c_data_type, int64_t y_data_type, int64_t b_bits,
               int64_t c_dim0, int64_t c_dim1, float M_ab, float M_c,
               int64_t A_zero_point, int64_t B_zero_point, int64_t C_zero_point,
               int64_t Y_zero_point);

// Fused quantized 1x1 convolution: Q(Conv(DQ(input), DQ(weights))) with the
// weights never leaving their packed 4-bit form. See QConvLowering.cpp.
//
// The geometry is fixed by construction -- 1x1 kernel, unit stride, unit
// dilation, no padding, no grouping -- which makes the convolution one dot
// product per output position down the channel axis, i.e. a GEMM with
// M = out_channels, K = in_channels, N = spatial_size. That is why no per-axis
// extents appear here the way they do in wrap_conv: every one of them would be
// a constant 1 or 0. `spatial_size` is the product of the output spatial dims,
// and unit stride with no padding makes the input's identical.
//
// Activation quantization is per-tensor, so input_scale/zp and output_scale/zp
// are scalars. Weight quantization is per OUTPUT CHANNEL, so weight_scales and
// weight_zero_points are device arrays of one value each per output channel --
// they cannot fold into scalars, and on a real model they arrive as external
// constants whose values are not even known at compile time.
//
// weights and weight_zero_points carry their LOGICAL element counts with an
// 8-bit element type; weight_bits == 4 means each byte holds two values, low
// nibble first. weight_dtype's signedness decides how a nibble widens.
//
// activation_dtype: HIPDNN_EP_DATATYPE_UINT16 (input and output).
// weight_dtype: HIPDNN_EP_DATATYPE_INT8 / UINT8 (storage of both weight
// arrays). bias is nullable; bias_dtype is meaningful only when it is non-null
// and is HIPDNN_EP_DATATYPE_UNSUPPORTED otherwise, meaning "no bias type".
int wrap_qconv(RuntimeState *state, const void *input, const void *weights,
               const void *weight_scales, const void *weight_zero_points,
               const void *bias, void *output, int64_t batch,
               int64_t in_channels, int64_t out_channels, int64_t spatial_size,
               int64_t activation_dtype, int64_t weight_dtype,
               int64_t weight_bits, int64_t bias_dtype, float input_scale,
               int64_t input_zp, float output_scale, int64_t output_zp);

// Native onnx.QLinearConv. 8-bit NCHW convolution with optional int32 bias.
// Input and output scales/zero-points are per-tensor (count == 1). Weight
// scale and zero point are per-tensor or one value per output channel.
// bias is nullable; bias_dtype is HIPDNN_EP_DATATYPE_INT32 when it is present
// and HIPDNN_EP_DATATYPE_UNSUPPORTED otherwise. pad_* are the begin pads.
int wrap_qlinear_conv(
    RuntimeState *state, const void *input, const void *input_scale,
    const void *input_zero_point, const void *weights, const void *weight_scale,
    const void *weight_zero_point, const void *output_scale,
    const void *output_zero_point, const void *bias, void *output,
    int64_t batch, int64_t in_channels, int64_t out_channels, int64_t height_in,
    int64_t width_in, int64_t height_out, int64_t width_out, int64_t kernel_h,
    int64_t kernel_w, int64_t stride_h, int64_t stride_w, int64_t pad_h,
    int64_t pad_w, int64_t dilation_h, int64_t dilation_w, int64_t group,
    int64_t input_dtype, int64_t weight_dtype, int64_t output_dtype,
    int64_t bias_dtype, int64_t input_scale_count, int64_t weight_scale_count,
    int64_t output_scale_count, int64_t input_zp_count, int64_t weight_zp_count,
    int64_t output_zp_count);

// Native onnx.QLinearMatMul. Rank-2 8-bit product, a is [M, K], b is [K, N],
// y is [M, N]. A's and Y's scale and zero-point counts are 1. B's counts are
// 1, or N for one value per output column. Dtypes are HIPDNN_EP_DATATYPE_INT8
// or UINT8.
int wrap_qlinear_matmul(RuntimeState *state, const void *a, const void *a_scale,
                        const void *a_zero_point, const void *b,
                        const void *b_scale, const void *b_zero_point,
                        const void *y_scale, const void *y_zero_point, void *y,
                        int64_t m, int64_t k, int64_t n, int64_t a_dtype,
                        int64_t b_dtype, int64_t y_dtype, int64_t a_scale_count,
                        int64_t b_scale_count, int64_t y_scale_count,
                        int64_t a_zp_count, int64_t b_zp_count,
                        int64_t y_zp_count);

// Fused Q(LpNormalization(DQ(x))) for UINT16 per-tensor QDQ, p=2, last axis.
// Inside: dequant -> RMS (scale = 1/sqrt(N), epsilon = 0) -> quant.
int wrap_qlpnormalization(RuntimeState *state, const void *input, void *output,
                          int64_t num_elements, int64_t norm_num_elements,
                          int64_t data_type, float input_scale,
                          int64_t input_zp, float output_scale,
                          int64_t output_zp, int64_t axis, int64_t p);

// Fused quantized sigmoid: Q(sigmoid(DQ(x))) for UINT16 per-tensor QDQ.
// Input and output scales stay separate because the activation changes
// values, so matching Q/DQ parameters never hold on LoRA/ORC sandwiches.
int wrap_qsigmoid(RuntimeState *state, const void *input, void *output,
                  int64_t num_elements, int64_t data_type, float input_scale,
                  int64_t input_zp, float output_scale, int64_t output_zp);

// Element-wise Where wrapper (NumPy-style multidirectional broadcasting,
// arbitrary rank). Computes output[i] = condition[i] ? x[i] : y[i] with
// per-operand broadcasting.
//
// Each operand is described by its own (shape, rank) pair: the shape array
// holds `rank` i64 dims in row-major order. Operand shapes are left-padded
// with 1s up to `out_rank` by the runtime, and dims of 1 are broadcast
// against the corresponding larger output dim. No fixed layout is assumed;
// any rank up to HIP_WHERE_MAX_RANK is supported.
//
//   condition: bool tensor (1 byte per element)
//   x, y, output: same data_type (HIPDNN_EP_DATATYPE_*)
int wrap_where(RuntimeState *state, void *condition, void *x, void *y,
               void *output, const int64_t *cond_shape, int64_t cond_rank,
               const int64_t *x_shape, int64_t x_rank, const int64_t *y_shape,
               int64_t y_rank, const int64_t *out_shape, int64_t out_rank,
               int64_t data_type);

// Bitwise operations depend only on element width. Shapes are host arrays
// of length rank, with binary inputs left-padded with ones. For NOT, b and
// b_shape are null. Kind values are defined in hip/bitwise_abi.h.
int wrap_bitwise(RuntimeState *state, const void *a, const void *b,
                 void *output, const int64_t *a_shape, const int64_t *b_shape,
                 const int64_t *out_shape, int64_t rank, int32_t element_bytes,
                 int32_t kind);

// Unified power entry: output = f(input; alpha, beta, gamma).
// data_type is HIPDNN_EP_DATATYPE_* (FLOAT=0, HALF=1, BFLOAT16=2).
//
// LLVM lowering always calls this symbol. For (0, 1, -1) and (0, 1, 0.5) the
// runtime uses HIP elementwise reciprocal and sqrt kernels (ONNX semantics).
// Other (alpha, beta, gamma) tuples are unsupported.
int wrap_power(RuntimeState *state, void *input, void *output,
               int64_t num_elements, int64_t data_type, double alpha,
               double beta, double gamma);

// Gather operation wrapper.
// `axis_size` = data.shape[axis]; `inner_size` = product of
// data.shape[axis+1:]. outer_size is derived as data_num_elements / (axis_size
// * inner_size).
int wrap_gather(RuntimeState *state, void *data, void *indices, void *output,
                int64_t axis, int64_t data_num_elements,
                int64_t indices_num_elements, int64_t output_num_elements,
                int64_t axis_size, int64_t inner_size,
                int64_t element_size_bytes, int64_t indices_element_size_bytes);

// Axis-0 gather whose data is disk-resident constant `constant_index`: rows
// are read from its source file on the host and copied into `output`.
// Synchronizes `state->stream`.
int wrap_gather_from_file(RuntimeState *state, int64_t constant_index,
                          void *indices, void *output, int64_t axis,
                          int64_t data_num_elements,
                          int64_t indices_num_elements,
                          int64_t output_num_elements, int64_t axis_size,
                          int64_t inner_size, int64_t element_size_bytes,
                          int64_t indices_element_size_bytes);

int wrap_gather_elements(RuntimeState *state, void *data, void *indices,
                         void *output, int64_t axis, int64_t rank,
                         const int64_t *data_shape,
                         const int64_t *indices_shape, int64_t num_elements,
                         int64_t element_size_bytes,
                         int64_t indices_element_size_bytes);

// Previous signature. Cached and EPContext bitcode compiled before `k_value`
// existed calls this symbol, so it stays. It always reads `k` from the device
// and waits for the stream.
int wrap_top_k(RuntimeState *state, void *x, void *k, void *values,
               void *indices, int64_t axis, int64_t largest, int64_t sorted,
               int64_t rank, const int64_t *x_shape, int64_t num_elements,
               int64_t data_type);

// New graphs call this. `k_value` is K when the compiler knows it (K is a
// constant), else -1. A known K launches without reading `k` back from the
// device, so the stream is not synchronized. With -1 the runtime reads `k`
// and waits for the stream.
int wrap_top_k_kvalue(RuntimeState *state, void *x, void *k, int64_t k_value,
                      void *values, void *indices, int64_t axis,
                      int64_t largest, int64_t sorted, int64_t rank,
                      const int64_t *x_shape, int64_t num_elements,
                      int64_t data_type);

// RandomNormalLike. `shape` is the output rank's sizes, including dynamic
// dims filled in by the HIP-to-LLVM lowering. The input tensor is not
// passed: only its shape was copied onto the output. `mean_bits` and
// `scale_bits` are the IEEE-754 bit patterns of the f32 attributes.
// `seed_bits` is the f32 bit pattern of the ONNX seed when `has_seed` is
// non-zero; otherwise the runtime picks a clock seed for this call.
// `data_type` is HIPDNN_EP_DATATYPE_* and must be a float type.
int wrap_random_normal_like(RuntimeState *state, void *output, int64_t rank,
                            const int64_t *shape, int64_t mean_bits,
                            int64_t scale_bits, int64_t seed_bits,
                            int64_t has_seed, int64_t data_type);

// ArgMax. `data_shape` is the input rank's sizes, including dynamic dims
// filled in by the HIP-to-LLVM lowering. `data_type` is HIPDNN_EP_DATATYPE_*.
// `keepdims` does not change the index count: the output buffer is one i64
// per reduced slice.
int wrap_arg_max(RuntimeState *state, void *data, void *indices, int64_t axis,
                 int64_t keepdims, int64_t select_last_index, int64_t rank,
                 const int64_t *data_shape, int64_t data_type);

int wrap_scatter_elements(RuntimeState *state, void *data, void *indices,
                          void *updates, void *output, int64_t axis,
                          int64_t reduction_id, int64_t rank,
                          const int64_t *data_shape,
                          const int64_t *indices_shape, int64_t num_updates,
                          int64_t element_size_bytes,
                          int64_t indices_element_size_bytes);

int wrap_compress(RuntimeState *state, void *input, void *condition,
                  void *output, int64_t flatten, int64_t axis,
                  int64_t input_rank, int64_t output_rank,
                  const int64_t *input_shape, const int64_t *output_shape,
                  int64_t condition_len, int64_t num_output_elements,
                  int64_t element_size_bytes);

int wrap_one_hot(RuntimeState *state, void *indices, void *depth, void *values,
                 void *output, int64_t axis, int64_t indices_rank,
                 int64_t output_rank, const int64_t *indices_shape,
                 const int64_t *output_shape, int64_t num_indices,
                 int64_t num_output_elements, int64_t element_size_bytes,
                 int64_t indices_element_size_bytes,
                 int64_t depth_element_size_bytes);

int wrap_ngram_hash_mapping(RuntimeState *state, void *input_ids,
                            void *multipliers, void *vocab_sizes,
                            void *past_ids, void *head_offsets,
                            void *eos_token_id, void *segment_ids,
                            void *hash_ids, void *present_ids, int64_t batch,
                            int64_t seq_len, int64_t max_ngram_size,
                            int64_t n_head_per_ngram, int64_t pad_id,
                            int64_t reset_on_eos, int64_t element_size_bytes);

// Range operation wrapper
int wrap_range(RuntimeState *state, void *start, void *limit, void *delta,
               void *output, int64_t output_num_elements, int64_t hip_dtype);

// Transpose operation wrapper (ONNX Transpose).
// Permutes the dimensions of `input` according to `perm` and writes the
// result to `output`.  `input_shape` and `perm` are host-side arrays of
// length `rank`; `num_elements` is the product of `input_shape`.
// `element_size_bytes` selects the kernel datapath (1/2/4/8 currently).
int wrap_transpose(RuntimeState *state, const void *input, void *output,
                   int64_t rank, const int64_t *input_shape,
                   const int64_t *perm, int64_t num_elements,
                   int64_t element_size_bytes);

// ReduceSum operation wrapper
// data_type: HIPDNN_EP_DATATYPE_* enum value identifying the element type.
// Supported types: HIPDNN_EP_DATATYPE_HALF, HIPDNN_EP_DATATYPE_INT32,
//                  HIPDNN_EP_DATATYPE_INT64.
// `inner_size` = product of input dims AFTER the reduced axis (1 for a
// trailing/contiguous reduce); enables strided reduction over a non-trailing
// axis (e.g. NCHW channel-axis LayerNorm2d).
int wrap_reduce_sum(RuntimeState *state, void *data, void *axes, void *output,
                    int64_t data_num_elements, int64_t output_num_elements,
                    int64_t axes_num_elements, int64_t data_type,
                    int64_t keepdims, int64_t noop_with_empty_axes,
                    int64_t inner_size);

// ReduceMean operation wrapper
// data_type: HIPDNN_EP_DATATYPE_* enum value identifying the element type.
// Supported types: HIPDNN_EP_DATATYPE_HALF (ONNX ReduceMean is float-domain).
// The division by the reduced-element count happens in-kernel, so a dynamic
// reduce axis is tolerated.
// `inner_size` = product of input dims AFTER the reduced axis (1 for a
// trailing/contiguous reduce); enables strided reduction over a non-trailing
// axis (e.g. NCHW channel-axis LayerNorm2d).
int wrap_reduce_mean(RuntimeState *state, void *data, void *axes, void *output,
                     int64_t data_num_elements, int64_t output_num_elements,
                     int64_t axes_num_elements, int64_t data_type,
                     int64_t keepdims, int64_t noop_with_empty_axes,
                     int64_t inner_size);

// Quantized ReduceSum (reduce_mode 0) / ReduceMean (1): Q(reduce(DQ(x))) in one
// kernel for per-tensor Q/DQ and one 8- or 16-bit integer data_type. The
// leading arguments are those of wrap_reduce_mean. The codes of a slice are
// added as integers and converted once with input_scale / output_scale.
int wrap_reduce_qdq(RuntimeState *state, void *data, void *axes, void *output,
                    int64_t data_num_elements, int64_t output_num_elements,
                    int64_t axes_num_elements, int64_t data_type,
                    int64_t keepdims, int64_t noop_with_empty_axes,
                    int64_t inner_size, int64_t reduce_mode, float input_scale,
                    int64_t input_zp, float output_scale, int64_t output_zp);

// ReduceL2 operation wrapper
// data_type: HIPDNN_EP_DATATYPE_* enum value identifying the element type.
// Supported types: HIPDNN_EP_DATATYPE_HALF, HIPDNN_EP_DATATYPE_FLOAT.
// Computes sqrt(sum(x^2)) in-kernel, so a dynamic reduce axis is tolerated.
// `inner_size` = product of input dims AFTER the reduced axis (1 for a
// trailing/contiguous reduce); enables strided reduction over a non-trailing
// axis.
int wrap_reduce_l2(RuntimeState *state, void *data, void *axes, void *output,
                   int64_t data_num_elements, int64_t output_num_elements,
                   int64_t axes_num_elements, int64_t data_type,
                   int64_t keepdims, int64_t noop_with_empty_axes,
                   int64_t inner_size);

// ReduceMax operation wrapper
// data_type: HIPDNN_EP_DATATYPE_* enum value identifying the element type.
int wrap_reduce_max(RuntimeState *state, void *data, void *axes, void *output,
                    int64_t data_num_elements, int64_t output_num_elements,
                    int64_t axes_num_elements, int64_t data_type,
                    int64_t keepdims, int64_t noop_with_empty_axes,
                    int64_t inner_size);

// ReduceMin operation wrapper
// data_type: HIPDNN_EP_DATATYPE_* enum value identifying the element type.
int wrap_reduce_min(RuntimeState *state, void *data, void *axes, void *output,
                    int64_t data_num_elements, int64_t output_num_elements,
                    int64_t axes_num_elements, int64_t data_type,
                    int64_t keepdims, int64_t noop_with_empty_axes,
                    int64_t inner_size);

// Cast operation wrapper (element type conversion)
// src_data_type and dst_data_type are HIPDNN_EP_DATATYPE_* enum values.
int wrap_cast(RuntimeState *state, void *input, void *output,
              int64_t num_elements, int64_t src_data_type,
              int64_t dst_data_type);

// GELU activation wrapper (uses custom HIP kernel)
// Applies GELU element-wise with support for exact or approximate mode
// data_type: HIPDNN_EP_DATATYPE_* (supports FLOAT, HALF, BFLOAT16, DOUBLE)
// approximate: 0 = exact (erf), 1 = tanh approximation
int wrap_gelu(RuntimeState *state, void *input, void *output,
              int64_t num_elements, int64_t data_type, int64_t approximate);

// Softplus activation wrapper (uses custom HIP kernel).
// data_type: HIPDNN_EP_DATATYPE_* (supports FLOAT, HALF only)
int wrap_softplus(RuntimeState *state, void *input, void *output,
                  int64_t num_elements, int64_t data_type);

// Fused com.microsoft.BiasGelu: Gelu_erf(data + broadcast(bias)).
// data_type: HIPDNN_EP_DATATYPE_* (supports FLOAT, HALF, BFLOAT16, DOUBLE)
int wrap_bias_gelu(RuntimeState *state, void *data, void *bias, void *output,
                   int64_t num_elements, int64_t bias_len, int64_t data_type);

// Fused com.microsoft.FastGelu: tanh-approx Gelu on (input + broadcast(bias)).
// bias_len == 0 means no bias (bias pointer ignored).
int wrap_fast_gelu(RuntimeState *state, void *input, void *bias, void *output,
                   int64_t num_elements, int64_t bias_len, int64_t data_type);

// LeakyRelu activation wrapper (uses custom HIP kernel).
// data_type: HIPDNN_EP_DATATYPE_* (supports FLOAT, HALF, DOUBLE)
// alpha: slope for negative values (default 0.01 per ONNX spec)
int wrap_leaky_relu(RuntimeState *state, void *input, void *output,
                    int64_t num_elements, int64_t data_type, double alpha);

// PRelu: Y = X >= 0 ? X : slope * X. slope broadcasts onto X. Shape pointers
// are host arrays of length rank (unused when rank is 0). data_type is
// HIPDNN_EP_DATATYPE_* (FLOAT, HALF, BFLOAT16, DOUBLE).
int wrap_prelu(RuntimeState *state, void *x, void *slope, void *output,
               const int64_t *x_shape, int64_t x_rank,
               const int64_t *slope_shape, int64_t slope_rank,
               const int64_t *out_shape, int64_t out_rank, int64_t data_type);

// Local response normalization across channels (axis 1). spatial is the
// product of dimensions after the channel axis. data_type is
// HIPDNN_EP_DATATYPE_* (FLOAT, HALF, BFLOAT16, DOUBLE).
int wrap_lrn(RuntimeState *state, const void *input, void *output, int64_t n,
             int64_t channels, int64_t spatial, int64_t size, double alpha,
             double beta, double bias, int64_t data_type);

// Trilu: keep the upper (upper != 0) or lower triangle of each [rows, cols]
// matrix. data_type is HIPDNN_EP_DATATYPE_* (FLOAT, HALF, BFLOAT16, DOUBLE).
int wrap_trilu(RuntimeState *state, void *input, void *output,
               int64_t input_elements, int64_t num_elements, int64_t rows,
               int64_t cols, int64_t k, int64_t upper, int64_t data_type);

// Swish activation wrapper (uses custom HIP kernel).
// data_type: HIPDNN_EP_DATATYPE_* (supports FLOAT, HALF, BFLOAT16, DOUBLE)
// alpha: sigmoid input scale (default 1.0 per ONNX spec)
// input_scale: x is first replaced by input_scale * x rounded to the element
// type (com.microsoft ScaledSiLU); 1.0 leaves it unchanged
int wrap_swish(RuntimeState *state, void *input, void *output,
               int64_t num_elements, int64_t data_type, double alpha,
               double input_scale);

// Element-wise power with a compile-time scalar exponent: y = x^exponent.
// data_type: HIPDNN_EP_DATATYPE_* (supports FLOAT, HALF, BFLOAT16, DOUBLE).
int wrap_pow(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type, double exponent);

// Fused SwiGLU wrapper: output = gate * sigmoid(gate) * up.
// All buffers have identical shape and data type.
int wrap_swiglu(RuntimeState *state, void *gate, void *up, void *output,
                int64_t num_elements, int64_t data_type);

// Half buffers with FP32 sigmoid and multiply intermediates. A nonzero
// round_before_cast rounds the last product to FP32 before it converts to half.
int wrap_swiglu_promoted(RuntimeState *state, void *gate, void *up,
                         void *output, int64_t num_elements, int64_t data_type,
                         int32_t round_before_cast);

// Clamped SwiGLU (hip.swiglu with activation_alpha / activation_beta /
// swiglu_limit): g = min(gate, limit), u = clamp(up, -limit, limit),
// output = g / (1 + exp(-alpha * g)) * (u + beta), in FP32. limit may be
// +inf. FLOAT, HALF and BFLOAT16.
int wrap_swiglu_clamped(RuntimeState *state, void *gate, void *up, void *output,
                        int64_t num_elements, int64_t data_type, float alpha,
                        float beta, float limit);

// GEGLU over [rows, 2 * half_cols] -> [rows, half_cols]:
// output[r, j] = input[r, j] * gelu_erf(input[r, half_cols + j]).
// data_type: HIPDNN_EP_DATATYPE_* (FLOAT, HALF).
int wrap_geglu(RuntimeState *state, void *input, void *output, int64_t rows,
               int64_t half_cols, int64_t data_type);

// Window-pool wrapper (uses custom HIP kernel).
// Generic ONNX MaxPool / AveragePool / LpPool over (N, C, D_1[, D_2[, D_3]])
// input with row-major output layout.  `pool_mode` (HIPDNN_EP_POOL_*) selects
// the per-window reduction: AVERAGE / MAX / LP.  When `has_indices=1` (MAX
// only), also writes per-output flat int64 indices into the unpadded input.
// `spatial_rank` selects how many of the three trailing axes
// (in_*, out_*, k*, s*, p*, dil*) are read; unused slots must be 1
// (kernel/dim) or 0 (pad).  `storage_order` and `ceil_mode` are pre-resolved
// at compile time and accepted only for ABI completeness.  `count_include_pad`
// is the AveragePool divisor selector; `p` is the LpPool norm exponent — both
// are ignored for the modes that don't use them.
// data_type: HIPDNN_EP_DATATYPE_* (supports FLOAT, HALF, BFLOAT16, DOUBLE).
int wrap_pool(RuntimeState *state, void *input, void *output, void *indices,
              int64_t data_type, int64_t pool_mode, int64_t spatial_rank,
              int64_t N, int64_t C, int64_t in0, int64_t in1, int64_t in2,
              int64_t out0, int64_t out1, int64_t out2, int64_t k0, int64_t k1,
              int64_t k2, int64_t s0, int64_t s1, int64_t s2, int64_t p0,
              int64_t p1, int64_t p2, int64_t dil0, int64_t dil1, int64_t dil2,
              int64_t storage_order, int64_t ceil_mode, int64_t has_indices,
              int64_t count_include_pad, int64_t p);
// hip.pool with channels_last: AVERAGE or MAX over K x K windows with stride
// K (K 2 or 4), no padding and no dilation, on input [N, H, W, C] into output
// [N, H / K, W / K, C]. data_type: HIPDNN_EP_DATATYPE_* (FLOAT, HALF,
// BFLOAT16).
int wrap_pool_tile_nhwc(RuntimeState *state, void *input, void *output,
                        int64_t data_type, int64_t pool_mode, int64_t N,
                        int64_t H, int64_t W, int64_t C, int64_t K);
// hip.pool with quantized I/O (its qdq_* attributes): the arguments of
// wrap_pool, then the parameters of the two ends. input and output hold codes
// of data_type (INT8, UINT8, INT16 or UINT16); the kernel dequantizes what it
// reads, reduces each window in float as wrap_pool does and quantizes what
// it writes. No argmax indices (`indices` null, has_indices 0).
int wrap_pool_qdq(RuntimeState *state, void *input, void *output, void *indices,
                  int64_t data_type, int64_t pool_mode, int64_t spatial_rank,
                  int64_t N, int64_t C, int64_t in0, int64_t in1, int64_t in2,
                  int64_t out0, int64_t out1, int64_t out2, int64_t k0,
                  int64_t k1, int64_t k2, int64_t s0, int64_t s1, int64_t s2,
                  int64_t p0, int64_t p1, int64_t p2, int64_t dil0,
                  int64_t dil1, int64_t dil2, int64_t storage_order,
                  int64_t ceil_mode, int64_t has_indices,
                  int64_t count_include_pad, int64_t p, float input_scale,
                  int64_t input_zp, float output_scale, int64_t output_zp);
// Resize wrapper (uses custom HIP kernel).
// Spatial-axis-only resize over (N, C, D_1[, D_2[, D_3]]) input; (N, C)
// pass-through.  `mode` (0=nearest, 1=linear), `coord_transform`
// (0=half_pixel, 1=asymmetric, 2=align_corners, 3=pytorch_half_pixel) and
// `nearest_mode` (0=round_prefer_floor) are pre-resolved at compile time
// from the ONNX string attributes.  data_type: HIPDNN_EP_DATATYPE_* (FLOAT,
// HALF,
// BFLOAT16, DOUBLE).

int wrap_resize(RuntimeState *state, void *input, void *output,
                int64_t data_type, int64_t spatial_rank, int64_t N, int64_t C,
                int64_t in0, int64_t in1, int64_t in2, int64_t out0,
                int64_t out1, int64_t out2, int64_t mode,
                int64_t coord_transform, int64_t nearest_mode);
// wrap_resize, but window axis i samples with ONNX scale `scale<i>` (output /
// input) when it is > 0 instead of out<i> / in<i>. Emitted when hip.resize
// carries `scales`.
int wrap_resize_scaled(RuntimeState *state, void *input, void *output,
                       int64_t data_type, int64_t spatial_rank, int64_t N,
                       int64_t C, int64_t in0, int64_t in1, int64_t in2,
                       int64_t out0, int64_t out1, int64_t out2, int64_t mode,
                       int64_t coord_transform, int64_t nearest_mode,
                       double scale0, double scale1, double scale2);

// GridSample (4-D NCHW). grid is (N, H_out, W_out, 2) with last dim (x, y).
// mode: 0=nearest, 1=bilinear; padding_mode: 0=zeros, 1=border, 2=reflection;
// align_corners: 0 or 1. data_type: HIPDNN_EP_DATATYPE_*
// (FLOAT/HALF/BFLOAT16/DOUBLE).
int wrap_grid_sample(RuntimeState *state, void *input, void *grid, void *output,
                     int64_t data_type, int64_t n, int64_t c, int64_t in_h,
                     int64_t in_w, int64_t out_h, int64_t out_w, int64_t mode,
                     int64_t padding_mode, int64_t align_corners);

// RoiAlign (4-D NCHW). rois is (num_rois, 4) as (x1, y1, x2, y2) in the same
// element type as input; batch_indices is (num_rois) int64. Output is
// (num_rois, C, out_h, out_w). sampling_ratio: 0 = adaptive. half_pixel: 1 =
// "half_pixel", 0 = "output_half_pixel". mode: 0=avg, 1=max. data_type:
// HIPDNN_EP_DATATYPE_* (FLOAT/HALF/BFLOAT16/DOUBLE).
int wrap_roi_align(RuntimeState *state, void *input, void *rois,
                   void *batch_indices, void *output, int64_t data_type,
                   int64_t n, int64_t c, int64_t in_h, int64_t in_w,
                   int64_t num_rois, int64_t out_h, int64_t out_w,
                   int64_t sampling_ratio, float spatial_scale,
                   int64_t half_pixel, int64_t mode);

// Global pool wrapper (uses custom HIP kernel).
// Treats the data as a flat [outer, reduce_size] matrix and writes one
// reduced value per row into output. Covers ONNX GlobalAveragePool /
// GlobalMaxPool / GlobalLpPool of any input rank >= 3:
//   outer       = N * C                       (leading two input dims)
//   reduce_size = D_1 * D_2 * ... * D_k       (product of spatial dims)
// data_type: HIPDNN_EP_DATATYPE_* (supports FLOAT, HALF, BFLOAT16, DOUBLE)
// mode      : HIPDNN_EP_GLOBAL_POOL_* (AVERAGE / MAX / LP)
// p         : LP-norm exponent; only consumed when mode == LP, otherwise
//             ignored. ONNX spec requires `p >= 1`; values below that are
//             rejected upstream during ONNX→HIP conversion.
int wrap_global_pool(RuntimeState *state, void *input, void *output,
                     int64_t outer, int64_t reduce_size, int64_t data_type,
                     int64_t mode, int64_t p);

// Rotary embedding operation wrapper.
//
// Supports M-RoPE / partial rotary embedding (rotary_dim < head_dim) and the
// two standard input layouts:
//   is_bnsh == 0 : BSNH [batch, seq_len, num_heads, head_dim]
//                  (also covers 3D [batch, seq_len, num_heads*head_dim])
//   is_bnsh != 0 : BNSH [batch, num_heads, seq_len, head_dim]
//                  (ONNX com.microsoft.RotaryEmbedding 4D default; GQA K/V)
// position_ids may be NULL: native ai.onnx RotaryEmbedding (opset >= 23)
// without position_ids ships cos/sin already position-expanded to
// [batch, seq_len, rotary_dim/2], and the kernel indexes them by the flat
// token position b*seq+s instead of looking up position_ids.
int wrap_rotary_embedding(RuntimeState *state, void *input, void *position_ids,
                          void *cos_cache, void *sin_cache, void *output,
                          int64_t interleaved, int64_t batch_size,
                          int64_t seq_len, int64_t num_heads, int64_t head_dim,
                          int64_t rotary_dim, int64_t cos_cache_num_elements,
                          int64_t element_size_bytes, int64_t is_bnsh);

// hip.mrotary_embedding. max_position is cos_cache dim 0; position_ids dims
// 1..2 and sin_cache dim 0 must agree with the input / cos_cache, else -1
// before any launch.
int wrap_mrotary_embedding(RuntimeState *state, void *input, void *position_ids,
                           void *cos_cache, void *sin_cache, void *output,
                           int64_t batch_size, int64_t seq_len,
                           int64_t num_heads, int64_t head_dim,
                           int64_t rotary_dim, int64_t max_position,
                           int64_t section_t, int64_t section_h,
                           int64_t section_w, int64_t mrope_layout, float scale,
                           int64_t element_size_bytes, int64_t position_batch,
                           int64_t position_seq_len, int64_t sin_rows);

// SimplifiedLayerNormalization / RMSNormalization operation wrapper
// norm_num_elements is the reduction width the lowering derived from `axis`
// (the product of the input dims from `axis` on). It is independent of
// scale_num_elements, which may cover several rows for a grouped norm.
// Each tensor has its own HIPDNN_EP_DATATYPE_* (FLOAT or HALF), e.g. an fp16
// input normalized with an fp32 scale into an fp16 output. Equal dtypes run
// the packed and narrow fast paths.
int wrap_rms_norm(RuntimeState *state, void *input, void *scale, void *output,
                  int64_t input_num_elements, int64_t scale_num_elements,
                  int64_t norm_num_elements, int64_t input_dtype,
                  int64_t scale_dtype, int64_t output_dtype, int64_t axis,
                  float epsilon, int64_t stash_type);
// hip.rms_norm {round_steps}: wrap_rms_norm with the bits of the separate fp32
// ops (hip_custom_kernels.h, hip_rms_norm_steps).
int wrap_rms_norm_steps(RuntimeState *state, void *input, void *scale,
                        void *output, int64_t input_num_elements,
                        int64_t scale_num_elements, int64_t norm_num_elements,
                        int64_t input_dtype, int64_t scale_dtype,
                        int64_t output_dtype, int64_t axis, float epsilon,
                        int64_t stash_type);

// LayerNormalization operation wrapper (standard ONNX opset 17+)
// bias, mean, inv_std may be nullptr when optional inputs/outputs are absent
int wrap_layer_normalization(RuntimeState *state, void *input, void *scale,
                             void *bias, void *output, void *mean,
                             void *inv_std, int64_t input_num_elements,
                             int64_t scale_num_elements,
                             int64_t element_size_bytes, int64_t axis,
                             float epsilon, int64_t stash_type);
// hip.layer_norm with quantized I/O (its qdq_* attributes): the arguments of
// wrap_layer_normalization, the type of the codes (data_type: INT8, UINT8,
// INT16 or UINT16; element_size_bytes is their size) and the parameters of
// the two ends. input and output hold codes; scale and bias are fp32; mean
// and inv_std are null.
int wrap_layer_normalization_qdq(
    RuntimeState *state, void *input, void *scale, void *bias, void *output,
    void *mean, void *inv_std, int64_t input_num_elements,
    int64_t scale_num_elements, int64_t element_size_bytes, int64_t axis,
    float epsilon, int64_t stash_type, int64_t data_type, float input_scale,
    int64_t input_zp, float output_scale, int64_t output_zp);

// Residual add fused with LayerNormalization over the last axis
// (hip.skip_layer_norm). beta, bias and input_skip_bias_sum may be nullptr.
// A skip with fewer elements than input holds the trailing rows and repeats
// over the input ([1, S, H] or [S, H] against [B, S, H]). A non-zero
// round_sum rounds the sum to the element type before normalizing.
int wrap_skip_layer_norm(RuntimeState *state, void *input, void *skip,
                         void *gamma, void *beta, void *bias, void *output,
                         void *input_skip_bias_sum, int64_t input_num_elements,
                         int64_t skip_num_elements, int64_t gamma_num_elements,
                         int64_t element_size_bytes, float epsilon,
                         int32_t round_sum);
// hip.skip_layer_norm with quantized I/O: the arguments of
// wrap_skip_layer_norm, the type of the codes (data_type), the parameters of
// the input and the output, and those of the skip. input, skip and output
// hold codes; gamma, beta and bias are fp32; there is no sum output.
int wrap_skip_layer_norm_qdq(
    RuntimeState *state, void *input, void *skip, void *gamma, void *beta,
    void *bias, void *output, void *input_skip_bias_sum,
    int64_t input_num_elements, int64_t skip_num_elements,
    int64_t gamma_num_elements, int64_t element_size_bytes, float epsilon,
    int32_t round_sum, int64_t data_type, float input_scale, int64_t input_zp,
    float output_scale, int64_t output_zp, float skip_scale, int64_t skip_zp);

// InstanceNormalization: y = scale * (x - mean) / sqrt(var + epsilon) + B
// with mean/var over spatial axes of each (N, C) slice. Input is (N,C,D1..Dn).
int wrap_instance_normalization(RuntimeState *state, void *input, void *scale,
                                void *bias, void *output, int64_t n, int64_t c,
                                int64_t spatial, int64_t data_type,
                                float epsilon);
// The same with quantized I/O (the op's qdq_* attributes): input and output
// hold codes of data_type (INT8, UINT8, INT16 or UINT16), scale and bias are
// fp32, and the four trailing arguments are the parameters of the two ends.
int wrap_instance_normalization_qdq(RuntimeState *state, void *input,
                                    void *scale, void *bias, void *output,
                                    int64_t n, int64_t c, int64_t spatial,
                                    int64_t data_type, float epsilon,
                                    float input_scale, int64_t input_zp,
                                    float output_scale, int64_t output_zp);

// BatchNormalization inference:
//   y = scale * (x - mean) / sqrt(var + epsilon) + B
// Mean and variance are supplied per-channel vectors. Input is (N, C, ...).
int wrap_batch_normalization(RuntimeState *state, void *input, void *scale,
                             void *bias, void *mean, void *variance,
                             void *output, int64_t n, int64_t c,
                             int64_t spatial, int64_t data_type, float epsilon);
// The same with quantized I/O, as wrap_instance_normalization_qdq: codes of
// data_type in input and output; fp32 scale, bias, mean and variance.
int wrap_batch_normalization_qdq(RuntimeState *state, void *input, void *scale,
                                 void *bias, void *mean, void *variance,
                                 void *output, int64_t n, int64_t c,
                                 int64_t spatial, int64_t data_type,
                                 float epsilon, float input_scale,
                                 int64_t input_zp, float output_scale,
                                 int64_t output_zp);

// GroupNorm (also InstanceNorm with groups == c) with a fused epilogue:
//   y = act(scale * (x - mean) * inv_std + bias + residual)
// channels_last 0 is NCHW, 1 is NHWC. residual has the layout of output and
// may be null. activation 0 is none, 1 SiLU, 2 ReLU, 3 LeakyReLU with slope
// alpha.
int wrap_group_norm(RuntimeState *state, void *input, void *scale, void *bias,
                    void *residual, void *output, int64_t n, int64_t c,
                    int64_t spatial, int64_t groups, int64_t channels_last,
                    int64_t activation, int64_t data_type, float alpha,
                    float epsilon);
// The same with quantized I/O, as wrap_instance_normalization_qdq. This form
// has no residual, and its activation is none or SiLU.
int wrap_group_norm_qdq(RuntimeState *state, void *input, void *scale,
                        void *bias, void *output, int64_t n, int64_t c,
                        int64_t spatial, int64_t groups, int64_t channels_last,
                        int64_t activation, int64_t data_type, float epsilon,
                        float input_scale, int64_t input_zp, float output_scale,
                        int64_t output_zp);

// com.microsoft GatedRMSNorm:
//   y = x * rsqrt(mean(x^2) + epsilon) * scale * act(gate)
// over groups of norm_size consecutive elements; norm_size is the scale
// length. activation 0 is sigmoid, 1 is SiLU.
int wrap_gated_rms_norm(RuntimeState *state, void *input, void *scale,
                        void *gate, void *output, int64_t input_num_elements,
                        int64_t norm_size, int64_t input_dtype,
                        int64_t scale_dtype, int64_t gate_dtype,
                        int64_t output_dtype, int64_t activation,
                        float epsilon);

// com.microsoft EngramGate. key / query / output / normed are
// (B, S, hc, hidden), value is (B, S, hidden), scales are (hc, hidden).
// conv_scale may be null; normed may be null and requires conv_scale.
int wrap_engram_gate(RuntimeState *state, void *key, void *query, void *value,
                     void *key_scale, void *query_scale, void *conv_scale,
                     void *output, void *normed, int64_t key_num_elements,
                     int64_t hc, int64_t hidden, int64_t element_size_bytes,
                     float epsilon);
// com.microsoft HyperConnectionPreMix. streams hold rows * branches * hidden
// elements. feature_gate 0 is a per-branch gate, 1 is per (branch, hidden).
// a_quant/a_scale (nullable): int8 copy of `output` for
// hip.matmul_nbits_group, written when hip_norm_quant_supported() accepts it.
int wrap_hyper_connection_pre_mix(
    RuntimeState *state, void *streams, void *pre_mix, void *output,
    int64_t stream_num_elements, int64_t branches, int64_t hidden,
    int64_t feature_gate, int64_t gate_sigmoid, int64_t element_size_bytes,
    float reduction_scale, void *a_quant, void *a_scale);
// hip.hyper_connection_up_pre_mix (fp16): wrap_swish into silu_out,
// wrap_matmul_nbits into gate, then wrap_hyper_connection_pre_mix with a
// feature gate. Up to 4 rows with symmetric int4 weights run as one kernel
// and leave silu_out and gate unwritten. Otherwise, without zero points or
// bias and with a sigmoid gate, the matmul and pre-mix after the Swish are
// wrap_matmul_nbits_hc_pre_mix. data_type is wrap_swish's.
int wrap_hyper_connection_up_pre_mix(
    RuntimeState *state, int op_state_slot, void *x, void *weights,
    void *scales, void *zero_points, void *bias, void *streams, void *silu_out,
    void *gate, void *output, void *a_quant, void *a_scale, int64_t M,
    int64_t batch_count, int64_t K, int64_t N, int64_t bits, int64_t block_size,
    int64_t zp_elem_size, int64_t scale_elem_size, int64_t data_type,
    double silu_alpha, double silu_scale, int64_t stream_num_elements,
    int64_t branches, int64_t hidden, int64_t gate_sigmoid,
    float reduction_scale);

// com.microsoft HyperConnectionPostMix. stream_mix may be null (identity).
int wrap_hyper_connection_post_mix(RuntimeState *state, void *streams,
                                   void *block_output, void *post_mix,
                                   void *stream_mix, void *output,
                                   int64_t stream_num_elements,
                                   int64_t branches, int64_t hidden,
                                   int64_t feature_gate,
                                   int64_t element_size_bytes);

// PostMix fused with the following branchwise RMSNorm. stream_mix may be
// null. feature_gate and gate_activation match the HIP op. residual and
// normed are both written. a_quant/a_scale (nullable): int8 copy of `normed`,
// as for wrap_hyper_connection_pre_mix.
int wrap_hyper_connection_post_mix_norm(
    RuntimeState *state, void *streams, void *block_output, void *gate,
    void *stream_mix, void *norm_scale, void *residual, void *normed,
    int64_t stream_num_elements, int64_t branches, int64_t hidden,
    int64_t feature_gate, int64_t gate_activation, int64_t element_size_bytes,
    float epsilon, void *a_quant, void *a_scale);

// hip.hyper_connection_pre_mix and hip.hyper_connection_post_mix_norm (F32)
// with a Q8_1 copy of `output` / `normed` in `quantized`, quantized per row
// of `hidden` / `branches * hidden` values (hip_custom_kernels.h,
// hip_hyper_connection_pre_mix_q8_1, hip_hyper_connection_post_mix_norm_q8_1).
int wrap_hyper_connection_pre_mix_q8_1(
    RuntimeState *state, const float *streams, const float *pre_mix,
    float *output, void *quantized, int64_t stream_num_elements,
    int64_t branches, int64_t hidden, int64_t feature_gate,
    int64_t gate_sigmoid, float reduction_scale);
int wrap_hyper_connection_post_mix_norm_q8_1(
    RuntimeState *state, const float *streams, const float *block_output,
    const float *gate, const float *stream_mix, const float *norm_scale,
    float *residual, float *normed, void *quantized,
    int64_t stream_num_elements, int64_t branches, int64_t hidden,
    int64_t feature_gate, int64_t gate_activation, float epsilon);

// SkipSimplifiedLayerNormalization operation wrapper (Full MS spec)
// Computes: input_skip_bias_sum = input + skip [+ bias]
//           output = RMSNorm(input_skip_bias_sum) * gamma
// bias and input_skip_bias_sum may be nullptr (optional per MS spec)
// a_quant/a_scale (nullable): int8 copy of `output` for
// hip.matmul_nbits_group, written when hip_norm_quant_supported() accepts the
// shape and quant_block_size.
int wrap_skip_simplified_layer_norm(
    RuntimeState *state, void *input, void *skip, void *gamma, void *bias,
    void *output, void *input_skip_bias_sum, int64_t input_num_elements,
    int64_t gamma_num_elements, int64_t element_size_bytes, float epsilon,
    void *a_quant, void *a_scale, int64_t quant_block_size);

// Same op with an element size per tensor (bias shares skip's); emitted when
// they differ, e.g. an fp32 residual with fp16 skip/gamma/output, or when
// round_sum is set. A sum_element_size is ignored when input_skip_bias_sum is
// nullptr. round_sum gives the bits of a separate Add and wrap_rms_norm.
int wrap_skip_simplified_layer_norm_mixed(
    RuntimeState *state, void *input, void *skip, void *gamma, void *bias,
    void *output, void *input_skip_bias_sum, int64_t input_num_elements,
    int64_t gamma_num_elements, int64_t input_element_size,
    int64_t skip_element_size, int64_t gamma_element_size,
    int64_t output_element_size, int64_t sum_element_size, float epsilon,
    int32_t round_sum);

// MatMulNBits operation wrapper (quantized N-bit matrix multiplication)
// Dequantizes packed int4 weights and computes Y = A @ dequant(B)^T + bias
// A: [batch_count x M x K], B: [N x k_blocks x blob_size] (packed uint8)
// scales: [N x k_blocks], output: [batch_count x M x N]
// Optional: zero_points, g_idx (deprecated), bias - pass nullptr if absent
int wrap_matmul_nbits(
    RuntimeState *state,
    int op_state_slot,       // per-instance op-state slot (zp-cache home)
    const void *A,           // activation tensor
    const void *B,           // packed quantized weights
    const void *scales,      // per-block scale factors
    const void *zero_points, // per-block zero points (nullable)
    const void *g_idx,       // GPTQ group indices (nullable, deprecated)
    const void *bias,        // output bias [N] (nullable)
    void *output,            // result tensor
    int64_t M,               // rows per batch
    int64_t N,               // output columns
    int64_t K,               // inner dimension
    int64_t batch_count,     // number of batches
    int64_t bits,            // quantization bits (e.g. 4)
    int64_t block_size,      // quantization block size
    int64_t elem_size,       // element size in bytes
    int64_t zp_elem_size,    // zero_points element size: 1=uint8 packed, 2=fp16
    int64_t scale_elem_size); // scales element size in bytes: 2=fp16, 4=fp32

// MatMulNBits (no zero points / g_idx / bias) whose [rows, branches * hidden]
// output is the sigmoid feature gate of a HyperConnectionPreMix, fused:
//   output[r, h] = reduction_scale *
//                  sum_c streams[r, c, h] * sigmoid((A @ dequant(B)^T)[r,
//                  c*H+h])
// A: [rows, K], streams: [rows, branches * hidden], output: [rows, hidden].
// Prefill-sized int4 fp16 calls run one WMMA kernel; everything else runs
// wrap_matmul_nbits into a session scratch, then the pre_mix kernel.
int wrap_matmul_nbits_hc_pre_mix(
    RuntimeState *state, int op_state_slot, const void *A, const void *B,
    const void *scales, const void *streams, void *output, int64_t rows,
    int64_t N, int64_t K, int64_t bits, int64_t block_size, int64_t elem_size,
    int64_t scale_elem_size, int64_t branches, int64_t hidden,
    float reduction_scale, void *a_quant, void *a_scale);

// Bitsandbytes FP4/NF4 weight dequant. Writes row-major [N, K] f32.
// quant_type 0 is FP4 and 1 is NF4. Even indices read the high nibble.
int wrap_dequant_bnb4(RuntimeState *state, void *packed, void *absmax,
                      void *output, int64_t n, int64_t k, int64_t block_size,
                      int64_t quant_type);

// hip.matmul_nbits_group: 1-4 N-bit weights (no bias) that read the same
// activation A [batch_count x M x K]. Segment s has weight B<s>
// [N<s> x k_blocks x blob_size], scales<s> [N<s> x k_blocks] and, for
// asymmetric weights, zero_points<s> (zp_elem_size=1: uint8 packed at `bits`
// bits per value; zp_elem_size=2: fp16 [N<s>, k_blocks]); either every segment
// has zero points or none does.
// epilogue HIP_MATMUL_GROUP_EPI_CONCAT writes out<s> = A @ dequant(B<s>)^T;
// HIP_MATMUL_GROUP_EPI_SILU_MUL (nseg == 2, N0 == N1, fp16) writes
// out0 = silu(A @ dequant(B0)^T) * (A @ dequant(B1)^T). Unused segments pass
// nullptr and N = 0. a_quant/a_scale (nullable) hold A already quantized by
// its producer; they are read only when hip_norm_quant_supported() accepts
// the shape.
int wrap_matmul_nbits_group(
    RuntimeState *state, int op_state_slot, const void *A, int64_t nseg,
    const void *B0, const void *B1, const void *B2, const void *B3,
    const void *scales0, const void *scales1, const void *scales2,
    const void *scales3, const void *zero_points0, const void *zero_points1,
    const void *zero_points2, const void *zero_points3, void *out0, void *out1,
    void *out2, void *out3, int64_t N0, int64_t N1, int64_t N2, int64_t N3,
    int64_t M, int64_t K, int64_t batch_count, int64_t bits, int64_t block_size,
    int64_t elem_size, int64_t zp_elem_size, int64_t scale_elem_size,
    int64_t epilogue, const void *a_quant, const void *a_scale);

// GatherBlockQuantized operation wrapper (com.microsoft).
// Gather + block-wise dequantize: gather rows from `data` along
// `gather_axis` using `indices`, then dequantize the gathered rows using
// per-block `scales` and optional `zero_points`. Handles sub-byte
// unpacking when `bits == 4` (two values per byte, low nibble first).
//
// Shapes are passed as int64_t* arrays + ranks because both `data` and
// `indices` rank are arbitrary per ONNX spec. zero_points is nullable —
// when null, default is 0 for int4/uint4, 2^(bits-1) for uint8.
//
// Currently a stub — see lib/Runtime/real/gather_block_quantized.cpp.
int wrap_gather_block_quantized(
    RuntimeState *state,
    const void *data,        // packed quantized [r-rank]
    const void *indices,     // i32/i64 [q-rank]
    const void *scales,      // dequant scales (T2)
    const void *zero_points, // dequant zero points (nullable)
    void *output,            // dequantized output [q + (r-1)-rank]
    const int64_t *data_shape, int64_t data_rank, const int64_t *indices_shape,
    int64_t indices_rank, const int64_t *scales_shape, int64_t scales_rank,
    const int64_t *output_shape, int64_t output_rank,
    int64_t bits,       // 4 or 8
    int64_t block_size, // power of 2, >= 16
    int64_t gather_axis, int64_t quantize_axis,
    int64_t data_dtype,    // HIPDNN_EP_DATATYPE_* (uint8 packed)
    int64_t indices_dtype, // INT32 / INT64
    int64_t scales_dtype); // FLOAT / HALF / BFLOAT16

// wrap_gather_block_quantized with gather_axis 0 whose data is disk-resident
// constant `constant_index`: the selected rows are read from its source file
// on the host. Synchronizes `state->stream`.
int wrap_gather_block_quantized_from_file(
    RuntimeState *state, int64_t constant_index, const void *indices,
    const void *scales, const void *zero_points, void *output,
    const int64_t *data_shape, int64_t data_rank, const int64_t *indices_shape,
    int64_t indices_rank, const int64_t *scales_shape, int64_t scales_rank,
    const int64_t *output_shape, int64_t output_rank, int64_t bits,
    int64_t block_size, int64_t gather_axis, int64_t quantize_axis,
    int64_t data_dtype, int64_t indices_dtype, int64_t scales_dtype);

// QuantizeLinear / DequantizeLinear wrappers (ONNX opset 23).
//
//   quantize:   output = saturate((input / scale) + zero_point)
//   dequantize: output = (input - zero_point) * scale
//
// Output is elementwise the same shape as input, so only `input_shape` is
// passed. `scale_shape` plus `axis` / `block_size` select the granularity:
//   scale_rank == 0 (or a single element) .... per-tensor
//   scale_rank == 1 .......................... per-axis along `axis`
//   block_size > 0 ........................... blocked along `axis`
// `zero_point` is nullable; when null the zero point is 0 (symmetric).
// Its element type matches `output` for quantize and `input` for
// dequantize, so it needs no dtype parameter of its own.
//
// The ONNX `output_dtype` attribute is not forwarded. The importer maps each
// ONNX element type to a distinct MLIR type (UINT8 -> ui8, INT8 -> i8,
// UINT16 -> ui16, INT16 -> i16), so `output_dtype` below -- derived from the
// output memref -- already carries it. That equivalence only holds for the
// 8/16-bit integer types; a float8 output would need the attribute back.
//
// INT4 / UINT4 breaks it in the other direction: both import as i8 / ui8, so
// the dtype keeps the signedness but loses the width. Each side therefore
// takes an explicit bit width for its quantized end -- `output_bits` for
// quantize, `input_bits` for dequantize.
//
// `saturate` is carried across this boundary but goes no further: the
// custom-kernel entry point does not take it, because it only applies to
// float8 targets and the range clamp for every supported integer target is
// unconditional. Keeping it here preserves the attribute for a future float8
// path without letting the kernel branch on something inert.
//
// `precision` and `saturate` only exist on QuantizeLinear per the ONNX spec,
// so both are absent from the dequantize signature.
int wrap_quantize_linear(
    RuntimeState *state,
    const void *input,      // high precision (T1)
    const void *scale,      // T2
    const void *zero_point, // (nullable) same type as output
    void *output,           // quantized (T3); packed when output_bits == 4
    const int64_t *input_shape, int64_t input_rank, const int64_t *scale_shape,
    int64_t scale_rank,
    int64_t axis,       // may be negative; normalized by the wrapper
    int64_t block_size, // 0 = not blocked
    int64_t precision,  // 0 = take the scale's precision
    int64_t saturate,   // float8 only; not forwarded to the kernel
    int64_t input_dtype, int64_t scale_dtype, int64_t output_dtype,
    // Value width of `output` and `zero_point`: 8 or 16 to match
    // output_dtype, or 4 for ONNX INT4/UINT4. At 4 the dtype supplies only
    // the signedness, `zero_point` is packed, and only the first
    // ceil(numel/2) bytes of `output` are written -- two values per byte, low
    // nibble first. The caller still sizes that buffer by the logical element
    // count, so its upper half is left untouched. `input_shape` stays logical.
    int64_t output_bits);

int wrap_dequantize_linear(
    RuntimeState *state,
    const void *input,      // quantized (T1); packed when input_bits == 4
    const void *scale,      // T2
    const void *zero_point, // (nullable) same type as input
    void *output,           // high precision (T3)
    const int64_t *input_shape, int64_t input_rank, const int64_t *scale_shape,
    int64_t scale_rank,
    int64_t axis,       // may be negative; normalized by the wrapper
    int64_t block_size, // 0 = not blocked
    int64_t input_dtype, int64_t scale_dtype, int64_t output_dtype,
    // Value width of `input` and `zero_point`: 8, 16, or 32 to match
    // input_dtype, or 4 for ONNX INT4/UINT4. 32 is signed only and has no
    // quantize counterpart, matching ONNX giving DequantizeLinear an int32
    // input but QuantizeLinear no int32 output; it carries a conv or gemm bias
    // quantized at input_scale * weight_scale. At 4 the dtype supplies only
    // the signedness and both buffers hold ceil(numel/2) bytes, two values per
    // byte, low nibble first, over the flattened row-major sequence.
    // `input_shape` stays logical either way.
    int64_t input_bits);

// QMoE operation wrapper (quantized Mixture-of-Experts)
// Routes tokens to top-k experts, performs quantized MLP per expert,
// applies activation (SwiGLU/GeGLU, or relu2 with swiglu_fusion=0), and
// combines results.
// Optional pointer args: pass nullptr if the corresponding input is absent.
// routing_type: SOFTMAX routes by softmax(router_probs) (or router_weights);
// SIGMOID_BIAS reads fp32 logits in router_probs, selects the top-k of
// sigmoid + correction_bias, and weights by the selected sigmoid scores,
// divided by their sum plus routing_norm_eps when normalize_routing_weights,
// times routed_scaling_factor.

// Expert offload for one wrap_qmoe call: the fc1/fc2 weights, scales, and bias
// are disk-resident constant indices (-1 for an absent bias), and `node` is
// this call's position among the num_nodes offloaded QMoE calls. When all of
// their experts fit in device memory, each node uploads its tables once;
// otherwise experts are served from a bounded slot cache.
typedef struct {
  int64_t constants[6]; // fc1 weights, scales, bias, fc2 weights, scales, bias
  int64_t node;
  int64_t num_nodes;
} hipdnn_qmoe_offload_t;

int wrap_qmoe(
    RuntimeState *state,
    const void *input,           // [num_tokens, hidden_size]
    const void *router_probs,    // [num_tokens, num_experts]
    const void *router_weights,  // (nullable) ONNX v1.25+ routing weights
    const void *fc1_weights,     // [num_experts, fusion*inter, hidden/pack]
    const void *fc1_scales,      // [num_experts, fusion*inter, hidden/bs]
    const void *fc1_bias,        // (nullable) [num_experts, fusion*inter]
    const void *fc2_weights,     // [num_experts, hidden, inter/pack]
    const void *fc2_scales,      // [num_experts, hidden, inter/bs]
    const void *fc2_bias,        // (nullable) [num_experts, hidden]
    const void *fc3_weights,     // (nullable) unfused SwiGLU
    const void *fc3_scales,      // (nullable)
    const void *fc3_bias,        // (nullable)
    const void *fc1_zero_points, // (nullable) fc1 dequant zero points
    const void *fc2_zero_points, // (nullable) fc2 dequant zero points
    const void *fc3_zero_points, // (nullable) fc3 dequant zero points
    void *output,                // [num_tokens, hidden_size]
    int64_t num_tokens, int64_t hidden_size, int64_t inter_size,
    int64_t num_experts, int64_t k, int64_t expert_weight_bits,
    int64_t block_size, int64_t swiglu_fusion,
    int64_t activation_type, // HIPDNN_EP_QMOE_ACTIVATION_*
    float activation_alpha, float activation_beta, float swiglu_limit,
    int64_t normalize_routing_weights, int64_t elem_size,
    const void *correction_bias, // (nullable) [num_experts] fp32
    int64_t routing_type,        // HIPDNN_EP_QMOE_ROUTING_*
    float routed_scaling_factor, float routing_norm_eps,
    // (nullable) when set, the six fc1/fc2 expert pointers are ignored
    const hipdnn_qmoe_offload_t *offload);

// com.amd QMoE operation wrapper (LatentMoE).
//
// Independent pipeline from wrap_qmoe above (com.microsoft QMoE): sigmoid +
// correction-bias routing (vs softmax), relu2 activation (vs SwiGLU), and a
// mandatory latent projection + shared-expert branch. Shares only sub-kernels
// with lib/Runtime/real/qmoe.cpp, not any code path. Hip_QMoEAmdOp in
// include/hip/Dialect/Hip/IR/HipOps.td carries the full op semantics.
//
// activation_type / routing_type use the HIPDNN_EP_QMOE_AMD_* identifiers
// below. Only relu2 and sigmoid are implemented; any other value is rejected
// rather than silently computed as relu2/sigmoid.
//
// All 15 inputs are required (no optional operands, unlike wrap_qmoe).
// Weight packing matches MatMulNBits convention: uint8 packed int4,
// dequantized = (quantized - 8) * scale, always symmetric (no zero_points
// input for this op).

int wrap_qmoe_amd(
    RuntimeState *state,
    const void *hidden_states,       // [num_tokens, hidden_size]
    const void *fc1_experts_weights, // [num_experts, moe_inter, latent/pack]
    const void *fc1_experts_scales,  // [num_experts, moe_inter, latent/bs]
    const void *fc2_experts_weights, // [num_experts, latent, moe_inter/pack]
    const void *fc2_experts_scales,  // [num_experts, latent, moe_inter/bs]
    const void *fc1_latent_weights,  // [latent, hidden/pack]
    const void *fc1_latent_scales,   // [latent, hidden/bs]
    const void *fc2_latent_weights,  // [hidden, latent/pack]
    const void *fc2_latent_scales,   // [hidden, latent/bs]
    const void *shared_fc1_weights,  // [shared_inter, hidden/pack]
    const void *shared_fc1_scales,   // [shared_inter, hidden/bs]
    const void *shared_fc2_weights,  // [hidden, shared_inter/pack]
    const void *shared_fc2_scales,   // [hidden, shared_inter/bs]
    const void *router_weight,       // [hidden, num_experts], dense/unquantized
    const void *correction_bias,     // [num_experts]
    void *output,                    // [num_tokens, hidden_size]
    int64_t num_tokens, int64_t hidden_size, int64_t latent_size,
    int64_t moe_intermediate_size, int64_t shared_intermediate_size,
    int64_t num_experts, int64_t k, int64_t expert_weight_bits,
    int64_t block_size, int64_t normalize_routing_weights,
    int64_t use_correction_bias, float routed_scaling_factor,
    int64_t activation_type, // HIPDNN_EP_QMOE_AMD_ACTIVATION_*
    int64_t routing_type,    // HIPDNN_EP_QMOE_AMD_ROUTING_*
    int64_t elem_size);

// CausalConvWithState operation wrapper (stateful causal depthwise convolution)
// Used by Gated DeltaNet (Qwen3.5) and Mamba models.
// Performs causal depthwise convolution with carry state for incremental
// decode. The convolution is causal (looks only at current and past positions)
// and depthwise (each channel convolved independently). Input layout is
// channels-first (batch, channels, seq_len) unless channels_last is set, which
// makes input and output (batch, seq_len, channels). Weight layout: (channels,
// 1, kernel_size) for 1D depthwise.
//   bias:       nullable - per-channel bias (channels)
//   past_state: nullable - carry state from previous step (batch, channels,
//   k-1) activation: 0=none, 1=silu/swish
int wrap_causal_conv_with_state(
    RuntimeState *state,
    int op_state_slot,  // per-instance op-state slot (descriptor cache home)
    const void *input,  // (batch, channels, seq_len), or (batch, seq_len,
                        // channels) when channels_last
    const void *weight, // (channels, 1, kernel_size)
    const void *bias,   // nullable, (channels)
    const void *past_state, // nullable, (batch, channels, kernel_size - 1)
    void *output,           // same layout as input
    void *present_state,    // (batch, channels, kernel_size - 1)
    int64_t batch_size, int64_t channels, int64_t seq_len, int64_t kernel_size,
    int64_t ndim,
    int64_t activation, // 0=none, 1=silu/swish
    int64_t element_size_bytes,
    // 0=channels-first, 1=channels-last. Permutes input and output only: the
    // carry state is (batch, channels, k-1) either way. ndim=1 only, and only
    // on the custom-kernel fast paths -- the MIOpen fallback is channels-first.
    int64_t channels_last,
    // Tap spacing; the state then holds (kernel_size - 1) * dilation
    // positions. Values > 1 require state_channels_last.
    int64_t dilation,
    // 1 = carry state is (batch, state_len, channels). Requires channels_last.
    int64_t state_channels_last);

// Packed token-major causal depthwise convolution.
// input/output: [total_tokens, channels]
// weight: [channels, 1, kernel_size]
// cumulative_sequence_length: int32 [batch + 1], device memory
// initial_state/final_state: [batch, channels, state_len], may alias
// state_len = (kernel_size - 1) * dilation
// activation: 0=none, 1=silu/swish
int wrap_varlen_causal_conv_with_state(
    RuntimeState *state, const void *input, const void *weight,
    const void *cumulative_sequence_length, const void *bias,
    const void *initial_state, void *output, void *final_state,
    int64_t total_tokens, int64_t channels, int64_t batch, int64_t kernel_size,
    int64_t dilation, int64_t state_len, int64_t activation,
    int64_t element_size_bytes);

//==============================================================================
// ONNX Gemm via custom hip_gemm
//==============================================================================
// Y = alpha * op(A) * op(B) + beta * C
// op(A) shape: [M, K], op(B) shape: [K, N], C optional broadcastable to [M, N]
// LinearAttention operation wrapper (com.microsoft.LinearAttention)
// Unified linear attention with recurrent state for autoregressive decoding
// and prefill. Supports update rules: linear(0), gated(1), delta(2),
// gated_delta(3).
// All tensor inputs use packed 3D format [B, T, H*D] except past/present
// state which is 4D [B, H_kv, d_k, d_v].
// Head counts are three-way:
//   - Hq : query heads
//   - Hkv: KV state heads
//   - Nk : number of key heads in the packed key tensor (Nk divides H_kv when
//          multiple KV heads share a K head; Nk < Hkv).
// Supports both standard GQA (Hq >= Hkv, Hq % Hkv == 0) and inverse GQA
// (Hq < Hkv, Hkv % Hq == 0).  The output tensor's last dim is max(Hq, Hkv)*d_v,
// packed in Q-head order for standard GQA and KV-head order for inverse GQA.
// Optional pointer args: pass nullptr if the corresponding input is absent.
// io_type types query/key/value/beta/output and state_type types
// past_state/decay/present_state; each is HIPDNN_EP_DATATYPE_FLOAT (0),
// HIPDNN_EP_DATATYPE_HALF (1) or HIPDNN_EP_DATATYPE_BFLOAT16 (2). They are
// equal for an ordinary op; a mixed pair is an fp32 recurrence fed by
// fp16/bf16 activations.
// Optional gate prologue, applied on the fly: when decay_bias/decay_scale
// ([Hkv] fp32) are non-null, decay is the raw per-head projection
// [B, seq_len, Hkv] typed io_type and the log-decay is
// decay_scale[h] * softplus(decay + decay_bias[h]) (state_type must be fp32);
// beta_sigmoid != 0 reads beta as sigmoid(beta) rounded to io_type. Pass
// nullptr / 0 when there is no gate prologue.
//
// decay_per_key_dim / beta_per_head describe the layout of the optional
// decay / beta tensors so the runtime can pick the correct stride. Values
// are ignored when the corresponding pointer is nullptr; compilers should
// pass 0 in that case.
//   decay_per_key_dim = 1  -> decay is [B, T, H_kv * d_k] (GLA / RWKV-6)
//                     = 0  -> decay is [B, T, H_kv]       (DeltaNet / RetNet)
//   beta_per_head     = 1  -> beta  is [B, T, H_kv]
//                     = 0  -> beta  is [B, T, 1]          (broadcast over
//                     heads)
int wrap_linear_attention(
    RuntimeState *state,
    const void *query,      // [B, T, Hq * dk]
    const void *key,        // [B, T, Nk * dk]
    const void *value,      // [B, T, H_kv * d_v]
    const void *past_state, // [B, H_kv, d_k, d_v] (nullable)
    const void *decay,      // [B, T, H_kv * d_k] or [B, T, H_kv] (nullable)
    const void *beta,       // [B, T, H_kv] or [B, T, 1] (nullable)
    void *output,           // [B, T, max(H_q, H_kv) * d_v]
    void *present_state,    // [B, H_kv, d_k, d_v]
    int64_t Hq, int64_t Hkv, int64_t Nk, int64_t decay_per_key_dim,
    int64_t beta_per_head, float scale, int64_t chunk_size,
    int64_t update_rule, // 0=linear, 1=gated, 2=delta, 3=gated_delta
    int64_t B, int64_t seq_len, int64_t dk, int64_t dv, int64_t io_type,
    int64_t state_type, const float *decay_bias, const float *decay_scale,
    int64_t beta_sigmoid);

// scale == 0 means 1 / sqrt(head_size_qk). qkv, decay, beta and output are
// packed over total_tokens. With cumulative_sequence_length, request b owns
// tokens [cu[b], cu[b+1]) and its own state slice; without it every request has
// total_tokens / batch tokens. decay and beta are f32 [.., num_heads_v], or
// with gate_f16 f16 with token stride gate_stride, e.g. the two halves of one
// [.., 2 * num_heads_v] projection.
int wrap_gated_delta_net(
    RuntimeState *state, const void *qkv, const void *decay, const void *beta,
    const void *cumulative_sequence_length, const float *initial_state,
    const float *a_log, const float *dt_bias, void *output, float *final_state,
    int64_t total_tokens, int64_t batch, int64_t num_heads_qk,
    int64_t num_heads_v, int64_t head_size_qk, int64_t head_size_v, float scale,
    int64_t element_size_bytes, int64_t gate_f16, int64_t gate_stride);

//===----------------------------------------------------------------------===//
// K-quant projections and token-major GQA (hip.quantize_q8_1,
// hip.skip_rms_norm_q8_1, hip.kquant_*, hip.token_major_gqa)
//===----------------------------------------------------------------------===//
//
// format_id is hip/kquant_abi.h's HIP_KQUANT_FORMAT_*. Activations are
// [batch_count, M, K]; packed weights [N, K].
// Each returns non-zero, before any launch, when the extents disagree.

// The value quantized is act(activation * input_scale) (input_activation a
// hip_kquant_quantize_input_t) times gate_act(gate) when `gate` is not null
// (gate_activation a hip_kquant_quantize_gate_t).
int wrap_quantize_q8_1(RuntimeState *state, const float *activation,
                       void *quantized_activation, int64_t M, int64_t K,
                       int64_t batch_count, float input_scale,
                       int64_t input_activation, const float *gate,
                       int64_t gate_activation);

// hip.row_program (hip_custom_kernels.h, hip_row_program): the rows', the
// vectors' and the outputs' pointers as arrays, `instructions` instructions
// of 4 int32 at `code`, on `rows_count` rows of K values; bit i of
// `half_rows` set when rows[i] holds F16 values.
int wrap_row_program(RuntimeState *state, const void *const *rows,
                     const float *const *vectors, void *const *outputs,
                     const int32_t *code, int64_t row_inputs,
                     int64_t vector_count, int64_t output_count,
                     int64_t instructions, int64_t registers,
                     int64_t rows_count, int64_t K, int64_t half_rows);

// hip.quantize_q8_1_row_scaled: `rows` rows [K], each divided by its divisor
// (hip_custom_kernels.h, hip_quantize_q8_1_row_scaled) into Q8_1, and the
// divisors [rows].
int wrap_quantize_q8_1_row_scaled(RuntimeState *state, const float *activation,
                                  void *quantized_activation, float *scales,
                                  int64_t rows, int64_t K, float amax_scale,
                                  float log_scale, float exponent_min,
                                  float exponent_max, float exp_scale,
                                  const float *multipliers);

// hip.rms_norm_q8_1 (hip_custom_kernels.h, hip_rms_norm_q8_1): rows of K
// values (M a batch), each group of group_width values RMS-normalized and
// multiplied by gamma (group_width or K values), into Q8_1. `gate`, when not
// null, multiplies the input by its SiLU first. input_elements must be the
// rows' values.
int wrap_rms_norm_q8_1(RuntimeState *state, const float *input,
                       const float *gamma, void *quantized_activation,
                       int64_t M, int64_t batch_count, int64_t K,
                       int64_t group_width, int64_t gamma_elements,
                       int64_t input_elements, float epsilon,
                       const float *gate);

// The leading three extents of each operand, which must agree. `normalized`,
// optional, receives the normalized value (the input's shape) as well.
int wrap_skip_rms_norm_q8_1(RuntimeState *state, const float *input,
                            const float *skip, const float *gamma, float *sum,
                            void *quantized_activation, int64_t input_dim0,
                            int64_t input_dim1, int64_t input_dim2,
                            int64_t skip_dim0, int64_t skip_dim1,
                            int64_t skip_dim2, int64_t gamma_elements,
                            int64_t sum_dim0, int64_t sum_dim1,
                            int64_t sum_dim2, int64_t quantized_dim0,
                            int64_t quantized_dim1, int64_t quantized_dim2,
                            int64_t K, float epsilon, float *normalized,
                            const float *skip_gamma, float skip_epsilon);

int wrap_kquant_matmul(RuntimeState *state, const float *activation,
                       const void *packed_weights, float *output, int64_t M,
                       int64_t N, int64_t K, int64_t batch_count,
                       int64_t format_id);

// hip.kquant_matmul_q8_1_parts: wrap_kquant_matmul_q8_1 of one activation by
// `parts` weights (rows from their offsets) into their outputs, N0.. rows
// each; one launch for a single row.
int wrap_kquant_matmul_q8_1_parts(
    RuntimeState *state, const void *quantized_activation, const void *weights0,
    const void *weights1, const void *weights2, const void *weights3,
    float *output0, float *output1, float *output2, float *output3, int64_t M,
    int64_t K, int64_t batch_count, int64_t format_id, int64_t parts,
    int64_t N0, int64_t N1, int64_t N2, int64_t N3);

int wrap_kquant_matmul_q8_1(RuntimeState *state,
                            const void *quantized_activation,
                            const void *packed_weights, float *output,
                            int64_t M, int64_t N, int64_t K,
                            int64_t batch_count, int64_t format_id,
                            void *quantized_output, int64_t output_activation,
                            int64_t quantized_rows, const float *values,
                            int64_t values_rows);

// activation(gate) * up of two packed projections; activation is a
// hip_kquant_glu_t (SiLU or GELU's tanh approximation).
int wrap_kquant_swiglu_q8_1(
    RuntimeState *state, const void *quantized_activation,
    const void *gate_weights, const void *up_weights, float *output,
    int64_t q8_dim0, int64_t q8_dim1, int64_t q8_dim2,
    int64_t gate_weight_bytes, int64_t up_weight_bytes, int64_t output_dim0,
    int64_t output_dim1, int64_t output_dim2, int64_t K, int64_t N,
    int64_t gate_format_id, int64_t up_format_id, int64_t activation,
    void *quantized_output, int64_t output_activation, int64_t quantized_rows);

// Each product below with a non-null quantized_output also writes its output
// there in Q8_1, as hip.quantize_q8_1 of it with input_activation
// output_activation (hipdnn_ep::kquant's quantize activation id) would.

// A mixture of experts' products. Packed weights are [expert_count, N, K];
// expert_ids [T, S] i32 choose an expert per route; route s of token t reads
// Q8_1 activation row (t, s % R) of [T, R, K]. bias (nullable) holds an f32
// row [expert_count, N] per expert added to its products.
int wrap_kquant_mul_mat_id_q8_1(
    RuntimeState *state, const void *quantized_activations,
    const void *packed_weights, const int32_t *expert_ids, float *output,
    int64_t token_count, int64_t activation_routes, int64_t selected_experts,
    int64_t expert_count, int64_t N, int64_t K, int64_t format_id,
    const void *bias, void *quantized_output, int64_t output_activation,
    int64_t quantized_rows);

// The GLU of each route's gate and up projections, [T, S, N], each with its
// expert's bias row when not null: SiLU(gate) * up, or with a positive limit
// hip.swiglu's clamped form (alpha, beta, limit), or with `gelu` GEGLU; with
// expert_rows the weights are one fused gate-up weight (hip_custom_kernels.h,
// hip_kquant_mul_mat_id_glu_q8_1).
int wrap_kquant_mul_mat_id_swiglu_q8_1(
    RuntimeState *state, const void *quantized_activations,
    const void *gate_weights, const void *up_weights, const int32_t *expert_ids,
    float *output, int64_t token_count, int64_t activation_routes,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    int64_t gate_format_id, int64_t up_format_id, const void *gate_bias,
    const void *up_bias, float alpha, float beta, float limit,
    void *quantized_output, int64_t output_activation, int64_t quantized_rows,
    int64_t gelu, int64_t expert_rows, int64_t gate_row_offset,
    int64_t up_row_offset);

// Activations [T, S, K] by their routes' experts, plus the expert's bias row
// when not null, times route_weights [T, S], added in route order: [T, N];
// plus addend [T, N] when not null - or, with shared_activation, the shared
// expert's down projection: Q8_1 shared_activation [T, shared_K] by
// shared_weights [N, shared_K] in shared_format_id - times
// sigmoid(addend_gate [T]) when that is not null; each route weight times its
// expert's expert_scale [E] when that is not null.
int wrap_kquant_mul_mat_id_weighted_sum_q8_1(
    RuntimeState *state, const void *quantized_activations,
    const void *packed_weights, const int32_t *expert_ids,
    const float *route_weights, float *output, int64_t token_count,
    int64_t selected_experts, int64_t expert_count, int64_t N, int64_t K,
    int64_t format_id, const void *bias, const float *addend,
    const float *addend_gate, const void *shared_activation,
    const void *shared_weights, int64_t shared_K, int64_t shared_format_id,
    const float *expert_scale);

// GGML's gated delta rule (hip_custom_kernels.h, hip_gated_delta_net_ggml):
// query and key [B, T, Hk, D], value [B, T, Hv, D], gate and beta
// [B, T, Hv], initial_state [B, Hv, D, D]; output the attention [B, T, Hv, D]
// and then `snapshots` states.
// GGML's GET_ROWS of a packed table (hip_custom_kernels.h,
// hip_kquant_get_rows): index_count rows of `width` values decoded into
// `output`.
int wrap_kquant_get_rows(RuntimeState *state, const void *table,
                         const int32_t *indices, float *output,
                         int64_t index_count, int64_t row_count, int64_t width,
                         int64_t format_id);

int wrap_gated_delta_net_ggml(RuntimeState *state, const float *query,
                              const float *key, const float *value,
                              const float *gate, const float *beta,
                              const float *initial_state, float *output,
                              int64_t batch, int64_t seq_len,
                              int64_t num_heads_qk, int64_t num_heads_v,
                              int64_t head_size, int64_t snapshots);

// The same, the states written into `cache_out` instead: slot n at element
// first_element + n * slot_stride, for n below `snapshots`; the rest of
// cache_out is `cache`'s cache_elements (nullable: as it is), copied unless
// it is cache_out.
// hip.set_rows: F32 rows [tokens, width] into rows indices[t] (index_bytes 4:
// i32, 8: i64) of the state [capacity, width] (state_bytes 2: f16, 4: f32),
// `output` `destination` with them written; each made ready first as
// hip.head_norm_rope makes it (cos, sin and norm null when not asked for).
int wrap_set_rows(RuntimeState *state, const float *rows, const void *indices,
                  const void *destination, void *output, int64_t tokens,
                  int64_t width, int64_t capacity, int64_t state_bytes,
                  int64_t index_bytes, const float *cos, const float *sin,
                  const float *norm, int64_t norm_width, float epsilon,
                  int64_t interleaved, int64_t rope_heads, int64_t rotary_dim);

// hip.head_norm_rope: F32 rows [tokens, width] head by head: RMS-normalized
// by `norm` [norm_width] (epsilon) when not null, rotated by cos and sin
// [tokens, rotary_dim / 2] (rope_heads heads, adjacent pairs when
// interleaved) when not null, times `scale`, into `output`.
int wrap_head_norm_rope(RuntimeState *state, const float *rows, float *output,
                        int64_t tokens, int64_t width, const float *cos,
                        const float *sin, const float *norm, int64_t norm_width,
                        float epsilon, float scale, int64_t interleaved,
                        int64_t rope_heads, int64_t rotary_dim);

int wrap_gated_delta_net_ggml_cache(
    RuntimeState *state, const float *query, const float *key,
    const float *value, const float *gate, const float *beta,
    const float *initial_state, const float *cache, float *output,
    float *cache_out, int64_t batch, int64_t seq_len, int64_t num_heads_qk,
    int64_t num_heads_v, int64_t head_size, int64_t snapshots,
    int64_t first_element, int64_t slot_stride, int64_t cache_elements);

// GGML's gated delta rule of one sequence over packed convolution rows
// (hip_custom_kernels.h, hip_gated_delta_net_ggml_packed); conv_state and
// new_state may be one buffer.
int wrap_gated_delta_net_ggml_packed(RuntimeState *state, const float *qkv,
                                     const float *alpha, const float *beta,
                                     const float *dt_bias, const float *a,
                                     const float *rule_state, float *output,
                                     float *new_state, int64_t tokens,
                                     int64_t heads_qk, int64_t heads_v,
                                     int64_t head_size, float norm_epsilon);

// hip.lightning_indexer: scores [tokens, keys] of q [tokens, heads, width]
// against k [keys, width] (k_bytes 2: f16, 4: f32), weighted by weights
// [tokens, heads], plus mask [mask_rows (1 or tokens), keys] (mask_bytes).
int wrap_lightning_indexer(RuntimeState *state, const float *q, const void *k,
                           const float *weights, const void *mask,
                           float *output, int64_t tokens, int64_t heads,
                           int64_t width, int64_t keys, int64_t mask_rows,
                           int64_t k_bytes, int64_t mask_bytes);

// hip.select_top_k: per row of `rows` F32 rows of n, the I32 indices of its
// k largest, in no order.
int wrap_select_top_k(RuntimeState *state, const float *input, int32_t *output,
                      int64_t rows, int64_t n, int64_t k);

// GGML's TOP_K_MASK (hip_custom_kernels.h, hip_top_k_mask): output [rows,
// cells] of element_bytes 2 (f16) or 4 (f32), mask [mask_rows, cells], picks
// [rows, picks]; score [rows, score_width], blocks [block_count, members] and
// extra [rows, extra_width] optional (null).
int wrap_top_k_mask(RuntimeState *state, const void *mask, const int32_t *top_k,
                    void *output, int64_t rows, int64_t cells,
                    int64_t mask_rows, int64_t picks, const float *score,
                    int64_t score_width, const int32_t *blocks,
                    int64_t block_count, int64_t members, const int32_t *extra,
                    int64_t extra_width, int64_t element_bytes);

// GGML's SSM_CONV of one sequence (hip_custom_kernels.h,
// hip_ssm_conv_ggml_cache_f32): x [tokens, channels], weights [channels,
// kernel], state and new_state [channels, kernel - 1] (may be one buffer),
// output [tokens, channels]; activation 1 is SiLU.
int wrap_ssm_conv_ggml_cache(RuntimeState *state, const float *x,
                             const float *weights, const float *conv_state,
                             float *output, float *new_state, int64_t tokens,
                             int64_t channels, int64_t kernel,
                             int64_t activation, const float *bias);

// A strided read made dense (hip_custom_kernels.h, hip_strided_gather):
// output [n0, n1, n2, n3], element i of it source element
// offset + sum(i_d * s_d).
// hip.matmul by a dense weight (MatmulOp::isDenseWeightProduct: a constant
// B, or an f16 or bf16 B by f32 A): A, B, output, M through transB as for
// wrap_hipblasLtMatmul, and the operands' data types (HIPDNN_EP_DATATYPE_*).
// A few rows by a matrix [N, K] read it as it is stored (a constant f32
// one, `constant_b`, as an exact bf16 copy when it has one), a prompt's rows
// by a matrix of a few outputs in one kernel, others take hipBLASLt (a
// half-precision B widened to f32 first, or an f16 one's product in f16 for
// many rows). Built with the ggml path (HIPDNN_EP_BUILD_GGML).
int wrap_dense_weight_matmul(RuntimeState *state, int32_t op_state_slot,
                             const void *A, const void *B, void *output,
                             int64_t M, int64_t N, int64_t K,
                             int64_t batch_count, int64_t b_batch_stride,
                             int64_t transA, int64_t transB, int64_t a_type,
                             int64_t b_type, int64_t constant_b);

// Narrows `count` f32 values into a bf16 copy and sets the device int when
// any value is not a bf16 value (hip_ggml_narrow_exact's signature).
typedef int (*hipdnn_ep_narrow_exact_fn)(void *stream, const float *source,
                                         void *narrowed, int64_t count,
                                         int *inexact);

// The constant f32 `weight` of `elements` values as a bf16 copy holding the
// same values, made by `narrow` once into the state of the hip.matmul at
// `slot` and kept for the session, within HIPDNN_EP_GGML_NARROW_WEIGHT_MB for
// all copies together (default 512; 0 makes none); made again when the
// weight is another allocation. Null when a value has no bf16 equal (then
// remembered for the weight), when the op's code runs on several weights in
// turn (it stops narrowing), or when the copy cannot be made.
// Runtime-internal.
const void *hipdnn_ep_matmul_narrowed_weight(RuntimeState *state, int32_t slot,
                                             const float *weight,
                                             int64_t elements,
                                             hipdnn_ep_narrow_exact_fn narrow);

int wrap_strided_gather(RuntimeState *state, const void *source, void *output,
                        int64_t element_bytes, int64_t n0, int64_t n1,
                        int64_t n2, int64_t n3, int64_t offset, int64_t s0,
                        int64_t s1, int64_t s2, int64_t s3);

// A mixture of experts' routing (hip/Kernels/include/hip_custom_kernels.h,
// hip_moe_route): logits [rows, expert_count] into weights and expert_ids
// [rows, selected_count]. `bias` [expert_count] is the sigmoid gate's
// selection bias, null for the other gates.
int wrap_moe_route(RuntimeState *state, const float *logits, float *weights,
                   int32_t *expert_ids, int64_t row_count, int64_t expert_count,
                   int64_t selected_count, int64_t gate,
                   float denominator_floor, int64_t delayed_softmax,
                   float scale, int64_t additive_floor, const float *bias);

// hip.prefetch: `bytes` of `data` (at most `limit`) read on a side stream
// into the last-level cache (hipdnn_ep_state_prefetch), unless the work it
// overlaps streams `competing_bytes` more than the cache holds or the
// projection's activation has more than a decode step's few `rows`.
int wrap_prefetch(RuntimeState *state, const void *data, int64_t bytes,
                  int64_t limit, int64_t competing_bytes, int64_t rows);

// GGML's selective state-space scan (hip_custom_kernels.h,
// hip_ssm_scan_strided_f32): output [B, T, H, D] of outputs and then the final
// states [B, H, D, S] (in final_states when it is not null); x, b and c at
// their sequence and token strides (elements); skip[h] * x added when skip is
// not null, dt_bias[h] to dt when dt_bias is not null.
int wrap_ssm_scan(RuntimeState *state, const float *states, const float *dt,
                  const float *a, const int32_t *ids, float *output,
                  int64_t state_rows, int64_t sequence_count,
                  int64_t token_count, int64_t head_count, int64_t head_width,
                  int64_t group_count, int64_t state_width, const float *x,
                  int64_t x_sequence_stride, int64_t x_token_stride,
                  const float *b, int64_t b_sequence_stride,
                  int64_t b_token_stride, const float *c,
                  int64_t c_sequence_stride, int64_t c_token_stride,
                  const float *skip, const float *dt_bias, float *final_states);

// query [B, S, H, D] and output [B, S, H, Dv] f32; key cache [B, C, G, D]
// and value cache [B, C, G, value_width] f16, the values its first Dv
// (value_dimension) columns; mask [1|B, 1, S, C] f16. written_rows (nullable)
// holds written_row_count i64 cache rows; sinks (nullable) one f32 logit per
// query head. max_visible, when not 0, bounds the finite entries of every
// mask row (hip.token_major_gqa's max_visible).
int wrap_token_major_gqa(RuntimeState *state, const float *query,
                         const void *key_cache, const void *value_cache,
                         const void *mask, float *output, int64_t batch_count,
                         int64_t query_tokens, int64_t query_heads,
                         int64_t kv_heads, int64_t cache_capacity,
                         int64_t head_dimension, int64_t value_dimension,
                         int64_t value_width, int64_t mask_batch_count,
                         int64_t mask_query_tokens, int64_t output_query_tokens,
                         float scale, const void *written_rows,
                         int64_t written_row_count, const void *sinks,
                         int64_t max_visible);

// fp16 only. past_* may alias present_*. head_size is query width / num_heads
// (/ (num_heads + 2 * kv_num_heads) for a packed query, when key and value
// are null and their dims ignored) and capacity is past_key dim 2; the
// remaining dims are runtime shapes that must agree with them, else -1 before
// any launch. gate may be null (gate_* ignored). q_norm_weight, k_norm_weight,
// position_ids, cos_cache and sin_cache are all null (their dims, section_*,
// mrope_layout and norm_epsilon ignored) or all set: the q/k norm and MRoPE
// prologue of hip_dynamic_sparse_attention, rotary width 2 * sum(section).
// past_sequence_length (device int32 [1]) may be null; when given it is the
// past length of the pair_format indexer that wrote selected_indices, whose
// dense rows (past + s + 1 <= max_selected) take positions 0, 1, ... in order.
int wrap_dynamic_sparse_attention(
    RuntimeState *state, const void *query, const void *key, const void *value,
    const void *past_key, const void *past_value, const void *selected_indices,
    const void *selected_counts, const void *seqlens_k, const void *gate,
    const void *q_norm_weight, const void *k_norm_weight,
    const void *position_ids, const void *cos_cache, const void *sin_cache,
    void *output, void *present_key, void *present_value, int64_t batch,
    int64_t seq_len, int64_t num_heads, int64_t kv_num_heads, int64_t head_size,
    int64_t capacity, int64_t max_selected, int64_t past_key_batch,
    int64_t past_key_heads, int64_t past_key_head_size,
    int64_t past_value_batch, int64_t past_value_heads,
    int64_t past_value_capacity, int64_t past_value_head_size,
    int64_t present_key_capacity, int64_t present_key_head_size,
    int64_t present_value_capacity, int64_t present_value_head_size,
    int64_t indices_rows, int64_t counts_rows, int64_t seqlens_len,
    int64_t key_batch, int64_t key_seq_len, int64_t key_width,
    int64_t value_batch, int64_t value_seq_len, int64_t value_width,
    int64_t gate_batch, int64_t gate_seq_len, int64_t gate_width,
    int64_t q_norm_len, int64_t k_norm_len, int64_t position_sections,
    int64_t position_batch, int64_t position_seq_len, int64_t cos_rows,
    int64_t cos_width, int64_t sin_rows, int64_t sin_width, int64_t section_t,
    int64_t section_h, int64_t section_w, int64_t mrope_layout, float scale,
    float norm_epsilon, const void *past_sequence_length);

// past_key may be null when past_len == 0; mask may be null (all visible).
// mask_* are ignored without a mask and cos_batch / sin_batch unless
// rotary_batched; shape disagreement returns -1 before any launch.
// With rotary_position_ids ([id_sections, id_batch, id_rows] int64),
// cos/sin_cache are [rotary_rows, rotary_width / 2] base tables and
// rotary_sections (host, rotary_width / 2 bytes) gives each frequency's MRoPE
// section, the ids row of its positions; without the ids, rotary_sections and
// id_* are ignored.
// selected_counts ([batch, seq_len] int32) may be null; when given it receives
// the number of valid entries of each selected_indices row. pair_format != 0
// (needs past_sequence_length and selected_counts, no mask) leaves the rows
// that select every position unwritten and lists the others' blocks in
// ascending order, for a paired wrap_dynamic_sparse_attention.
int wrap_sparse_attention_indexer(
    RuntimeState *state, const void *query, const void *query_norm_weight,
    const void *key_norm_weight, const void *cos_cache, const void *sin_cache,
    const void *mask, const void *past_sequence_length, const void *past_key,
    void *selected_indices, void *present_key, int64_t batch, int64_t seq_len,
    int64_t past_rows, int64_t present_rows, int64_t num_heads,
    int64_t head_size, int64_t rotary_width, int64_t rotary_rows,
    int64_t rotary_batched, int64_t compress_ratio, int64_t token_budget,
    int64_t element_size_bytes, int64_t past_batch, int64_t mask_batch,
    int64_t mask_len, int64_t cos_batch, int64_t sin_batch, int64_t sin_rows,
    float epsilon, float scale, const void *rotary_position_ids,
    const void *rotary_sections, int64_t id_sections, int64_t id_batch,
    int64_t id_rows, void *selected_counts, int64_t pair_format);

// com.microsoft PackedSparseAttentionIndexer, policy_mode = qsa. The query
// tokens of all requests are packed into [tokens, ...]; request b owns rows
// cumulative_sequence_lengths[b] .. cumulative_sequence_lengths[b + 1] - 1.
// key is null when query holds the packed query/key projection
// (packed_key != 0). past_* / present_* are fixed-capacity per-request state
// ([batch, state_capacity, head_size] prepared block keys,
// [batch, 2 * compress_ratio - 1, head_size] raw keys of the incomplete block,
// [batch, 2] int32 block / pending counts) and may alias. Every metadata array
// is read on the device, so the call never synchronizes with the host.
// cos_batch / sin_batch are ignored unless rotary_batched.
int wrap_packed_sparse_attention_indexer(
    RuntimeState *state, const void *query, const void *key,
    const void *query_norm_weight, const void *key_norm_weight,
    const void *cos_cache, const void *sin_cache,
    const void *cumulative_sequence_lengths, const void *past_sequence_lengths,
    const void *past_key_state, const void *past_kv_buffer,
    const void *past_state_lengths, void *selected_indices,
    void *selected_counts, void *present_key_state, void *present_kv_buffer,
    void *present_state_lengths, int64_t tokens, int64_t batch,
    int64_t num_heads, int64_t head_size, int64_t packed_key,
    int64_t rotary_width, int64_t rotary_rows, int64_t rotary_batched,
    int64_t cos_batch, int64_t sin_batch, int64_t sin_rows, int64_t cu_len,
    int64_t past_lengths_len, int64_t state_capacity, int64_t present_batch,
    int64_t present_capacity, int64_t buffer_batch,
    int64_t present_buffer_batch, int64_t lengths_batch,
    int64_t present_lengths_batch, int64_t compress_ratio, int64_t token_budget,
    int64_t element_size_bytes, float epsilon, float scale);

// com.microsoft SparsePagedAttention (attention_mode = selected_only,
// selected_kv_source = main), fp16 only. The query tokens of all requests are
// packed into [tokens, ...]; request b owns rows
// cumulative_sequence_length[b] .. cumulative_sequence_length[b + 1] - 1 and
// its past_seqlens[b] cached positions. key / value are first written into the
// paged caches [num_blocks, block_size, kv_num_heads, head_size] through
// block_table [batch, max_blocks] (-1 = unmapped), then every row attends to
// the first selected_counts entries of its selected_indices row (positions
// above the row's own are skipped). The *_out caches may alias the input
// caches; otherwise the input caches are copied first. scale must be resolved
// by the caller. Every metadata array is read on the device.
int wrap_sparse_paged_attention(
    RuntimeState *state, const void *query, const void *key, const void *value,
    const void *key_cache, const void *value_cache,
    const void *cumulative_sequence_length, const void *past_seqlens,
    const void *block_table, const void *selected_indices,
    const void *selected_counts, void *output, void *key_cache_out,
    void *value_cache_out, int64_t tokens, int64_t batch, int64_t num_heads,
    int64_t kv_num_heads, int64_t head_size, int64_t num_blocks,
    int64_t block_size, int64_t max_blocks, int64_t max_selected,
    int64_t element_size_bytes, float scale);

//==============================================================================
// ONNX Gemm via custom hip_gemm
//==============================================================================
// Y = alpha * op(A) * op(B) + beta * C
// op(A) shape: [M, K], op(B) shape: [K, N], C optional broadcastable to [M, N]
int wrap_gemm(RuntimeState *state, int op_state_slot, const void *A,
              const void *B, const void *C, void *output, int64_t M, int64_t N,
              int64_t K, float alpha, float beta, int64_t transA,
              int64_t transB, int64_t typeCode, int64_t cDim0, int64_t cDim1);
int wrap_gemm_typed(RuntimeState *state, int op_state_slot, const void *A,
                    const void *B, const void *C, void *output, int64_t M,
                    int64_t N, int64_t K, float alpha, float beta,
                    int64_t transA, int64_t transB, int64_t input_code,
                    int64_t cDim0, int64_t cDim1, int64_t output_code);

// hip.gemm_geglu: f16 GEMM with a bias whose [M, 2H] result feeds GEGLU:
//   P = input[M, K] @ weight[K, 2H] + bias[2H]
//   output[m, j] = P[m, j] * gelu_erf(P[m, H + j]),   j < H
// Runs one fused kernel where the device and shape allow; otherwise the dense
// GEMM into the session workspace, then wrap_geglu.
int wrap_gemm_geglu(RuntimeState *state, const void *input, const void *weight,
                    const void *bias, void *output, int64_t M, int64_t K,
                    int64_t H);

// Element-wise Equal. Operand shapes are passed as 4D (N, C, H, W), left-
// padded with 1 by the compiler; `data_type` is the INPUT (comparison
// operand) type and the output is always 1 byte per element. General ONNX
// multidirectional broadcast is handled by materialising any partially-
// broadcast operand to the output shape via hip_expand; scalar and same-shape
// operands take the kernel's direct path.
int wrap_equal(RuntimeState *state, void *a, void *b, void *output, int64_t a_n,
               int64_t a_c, int64_t a_h, int64_t a_w, int64_t b_n, int64_t b_c,
               int64_t b_h, int64_t b_w, int64_t out_n, int64_t out_c,
               int64_t out_h, int64_t out_w, int64_t data_type);

// Element-wise logical AND / OR on bool tensors (marshalled as 1-byte
// uint8 elements). Operand shapes are passed as 4D (N, C, H, W), left-padded
// with 1 by the compiler; ONNX multidirectional broadcast is materialised via
// hip_expand when an operand does not already match the output shape.
// `data_type` is a sentinel (i1 has no HIPDNN dtype slot) and is unused.
int wrap_or(RuntimeState *state, void *a, void *b, void *output, int64_t a_n,
            int64_t a_c, int64_t a_h, int64_t a_w, int64_t b_n, int64_t b_c,
            int64_t b_h, int64_t b_w, int64_t out_n, int64_t out_c,
            int64_t out_h, int64_t out_w, int64_t data_type);
int wrap_and(RuntimeState *state, void *a, void *b, void *output, int64_t a_n,
             int64_t a_c, int64_t a_h, int64_t a_w, int64_t b_n, int64_t b_c,
             int64_t b_h, int64_t b_w, int64_t out_n, int64_t out_c,
             int64_t out_h, int64_t out_w, int64_t data_type);

int wrap_abs(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type);
int wrap_neg(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type);
int wrap_not(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type);
// Element-wise IsNaN. `data_type` is the floating-point INPUT type. The
// output is always one byte per element (0 or 1), matching ONNX bool as
// consumed by wrap_where.
int wrap_isnan(RuntimeState *state, void *input, void *output,
               int64_t num_elements, int64_t data_type);

// ONNX NonZero wrapper.
// Returns the indices of the non-zero elements of `input` in row-major
// order, packed into `output` as a [R, N] int64 tensor where R is the
// input rank and N is the (data-dependent) number of non-zero entries.
// The caller pre-allocates the output buffer with capacity `output_capacity`
// elements along the N dim (the OnnxToHip pass uses `input_num_elements`
// as the upper bound); columns beyond the true count are left undefined.
//
// The kernel writes the true count N into the device i32 scalar `count_ptr`.
// The generated code reads it back to the host via `hipdnn_ep_readback_i32`
// (lowered from hip.readback_dim) and slices `output` to [R, N] so consumers
// and the ORT-reported output shape see the real extent, not the capacity.
//
// `input_dims` is the host array of the R input extents (the runtime copies it
// to the device so the kernel can decompose flat indices into coordinates).
//
// `input_data_type` is the HIPDNN_EP_DATATYPE_* value of the input tensor.
// Bool (ONNX `tensor(bool)`) is marshalled as 1-byte uint8 by the EP and
// reuses the INT8 slot here.
int wrap_nonzero(RuntimeState *state, void *input, void *output,
                 int32_t *count_ptr, int64_t input_num_elements,
                 int64_t input_rank, const int64_t *input_dims,
                 int64_t output_capacity, int64_t input_data_type);

// ONNX NonMaxSuppression wrapper. `boxes` is [num_batches, num_boxes, 4] f32,
// `scores` is [num_batches, num_classes, num_boxes] f32 and the three scalar
// inputs are device-resident. Writes up to `capacity` (batch, class, box)
// int64 triples to `selected` and the true triple count to the device i32
// `count_ptr`. `score_threshold` is ignored when `has_score_threshold` is 0.
// Runs on the host after a stream sync: selection is a short sequential scan
// per (batch, class) over at most `num_boxes` candidates.
int wrap_non_max_suppression(
    RuntimeState *state, const float *boxes, const float *scores,
    const int64_t *max_output_boxes_per_class, const float *iou_threshold,
    const float *score_threshold, int64_t *selected, int32_t *count_ptr,
    int64_t num_batches, int64_t num_classes, int64_t num_boxes,
    int64_t capacity, int64_t center_point_box, int64_t has_score_threshold);

// Synchronize the GPU stream (so the producing kernel has completed), then
// copy a single device-resident i32 scalar back to the host and return it.
// Used by hip.readback_dim to turn a kernel-computed runtime extent (e.g.
// NonZero's non-zero count) into a host value that can size dynamic shapes.
int32_t hipdnn_ep_readback_i32(RuntimeState *state, const void *device_scalar);

// Synchronize the GPU stream, then copy a small device-resident scalar of
// arbitrary byte width (1/2/4/8) into the caller-provided host buffer. The
// generic counterpart to hipdnn_ep_readback_i32, used by hip.readback_scalar to
// materialise a GPU-computed scalar (i64/f32/f16/...) on the host for shape
// arithmetic — e.g. the limit/start/delta of a data-dependent onnx.Range whose
// trip count is computed host-side. See the runtime impl for why a bare
// memref.load of a GPU scalar is incorrect on true-device-memory targets.
void hipdnn_ep_readback_scalar(RuntimeState *state, void *host_dst,
                               const void *device_scalar, int64_t num_bytes);

// ONNX Size wrapper (dynamic-shape path only).
//
// Static-shape Size ops are folded into arith.constant at OnnxToHip time
// and never reach this symbol. For inputs with at least one dynamic dim
// the HipToLLVM lowering computes `num_elements = prod(input.shape)` as
// a runtime i64 value (compile-time constants for static dims, MemRef
// descriptor `sizes[]` for dynamic dims) and calls this wrapper, which
// stores the 8-byte value into the rank-0 i64 output buffer on the GPU.
int wrap_size(RuntimeState *state, void *output, int64_t num_elements);
int wrap_cos(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type);
int wrap_erf(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type);
int wrap_sin(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type);
int wrap_ceil(RuntimeState *state, void *input, void *output,
              int64_t num_elements, int64_t data_type);
int wrap_round(RuntimeState *state, void *input, void *output,
               int64_t num_elements, int64_t data_type);
int wrap_atan(RuntimeState *state, void *input, void *output,
              int64_t num_elements, int64_t data_type);
int wrap_floor(RuntimeState *state, void *input, void *output,
               int64_t num_elements, int64_t data_type);
int wrap_exp(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type);
int wrap_sigmoid(RuntimeState *state, void *input, void *output,
                 int64_t num_elements, int64_t data_type);
int wrap_tanh(RuntimeState *state, void *input, void *output,
              int64_t num_elements, int64_t data_type);

// Row-wise softmax over a contiguous [rows, cols] buffer (last axis).
// data_type: HIPDNN_EP_DATATYPE_* (supports FLOAT, HALF, BFLOAT16)
int hip_softmax_typed(RuntimeState *state, const void *input, void *output,
                      int64_t rows, int64_t cols, int64_t data_type);
// The same with quantized I/O: input and output hold codes of data_type
// (INT8, UINT8, INT16 or UINT16) and the kernel computes
//   out = saturate(round(softmax((in - input_zp) * input_scale) / output_scale)
//                  + output_zp)
int hip_softmax_typed_qdq(RuntimeState *state, const void *input, void *output,
                          int64_t rows, int64_t cols, int64_t data_type,
                          float input_scale, int64_t input_zp,
                          float output_scale, int64_t output_zp);

// Log softmax over the last axis, x - max - log(sum(exp(x - max))): the same
// contract and types as hip_softmax_typed.
int hip_log_softmax_typed(RuntimeState *state, const void *input, void *output,
                          int64_t rows, int64_t cols, int64_t data_type);

// Softmax over the middle axis of a contiguous [outer, axis_len, inner] buffer.
// Groups of axis_len values are `inner` elements apart. inner == 1 is the row
// case. data_type: HIPDNN_EP_DATATYPE_* (FLOAT, HALF, BFLOAT16)
int hip_softmax_strided_typed(RuntimeState *state, const void *input,
                              void *output, int64_t outer, int64_t axis_len,
                              int64_t inner, int64_t data_type);

int wrap_log(RuntimeState *state, void *input, void *output,
             int64_t num_elements, int64_t data_type);

// Element-wise division with 4D ONNX broadcast (rank <= 4, left-padded).
// Higher ranks use wrap_elementwise_nd with HIP_ELEMENTWISE_BINARY_DIV.
// Computes output = lhs / rhs; materialises broadcast via hip_expand when
// an operand shape differs from the output shape.
int wrap_div(RuntimeState *state, void *lhs, void *rhs, void *output,
             int64_t lhs_n, int64_t lhs_c, int64_t lhs_h, int64_t lhs_w,
             int64_t rhs_n, int64_t rhs_c, int64_t rhs_h, int64_t rhs_w,
             int64_t out_n, int64_t out_c, int64_t out_h, int64_t out_w,
             int64_t data_type);

// CumSum operation wrapper (cumulative sum along an axis).
// `axis` is a rank-0 (scalar) GPU tensor whose i32/i64 value selects the
// reduction axis; the runtime is responsible for reading it (typically a
// single hipMemcpyAsync D2H or kernel-side load).
// `axis_dtype` is HIPDNN_EP_DATATYPE_INT32 / _INT64.
// `data_type` is HIPDNN_EP_DATATYPE_* of the data tensor.
int wrap_cumsum(RuntimeState *state, void *x, void *axis, void *y,
                const int64_t *data_shape, int64_t data_rank,
                int64_t num_elements, int64_t data_type, int64_t axis_dtype,
                int64_t exclusive, int64_t reverse);

// Pad operation wrapper (constant / reflect / edge / wrap modes).
// pads:           int64 1-D tensor [2 * num_axes]
//                 -- formatted as [x1_begin, ..., x1_end, ...]
// constant_value: nullable scalar tensor (only used when mode_id == 0)
// axes:           nullable int64 1-D tensor selecting axes; nullptr/empty
//                 means "all axes"
// mode_id:        0=constant, 1=reflect, 2=edge, 3=wrap
int wrap_pad(RuntimeState *state, void *data, void *pads, void *constant_value,
             void *axes, void *output, const int64_t *data_shape,
             int64_t data_rank, const int64_t *output_shape,
             int64_t output_rank, int64_t pads_num_elements,
             int64_t axes_num_elements, int64_t data_type, int64_t mode_id);

// Pad with compile-time pads: `lower_pads` is a host array holding the begin
// pad of every axis (length `rank`). Never reads device memory or syncs the
// stream. Modes as in wrap_pad. `constant_value` is a host pointer to the fill
// value (one element of `data_type`) for constant mode, or null for zero.
int wrap_pad_static(RuntimeState *state, void *data, void *output,
                    const int64_t *data_shape, const int64_t *output_shape,
                    const int64_t *lower_pads, int64_t rank, int64_t data_type,
                    int64_t mode_id, const void *constant_value);

// Tile operation wrapper.
// repeats: int64 1-D tensor of length `data_rank`.
int wrap_tile(RuntimeState *state, void *input, void *repeats, void *output,
              const int64_t *input_shape, int64_t input_rank,
              const int64_t *output_shape, int64_t output_rank,
              int64_t data_type);

// Expand operation wrapper (NumPy-style broadcasting to a target shape).
int wrap_expand(RuntimeState *state, void *input, void *shape, void *output,
                const int64_t *input_shape, int64_t input_rank,
                const int64_t *output_shape, int64_t output_rank,
                int64_t data_type);

// ReduceProd operation wrapper. Same calling convention as wrap_reduce_sum
// / wrap_reduce_max.
int wrap_reduce_prod(RuntimeState *state, void *data, void *axes, void *output,
                     int64_t data_num_elements, int64_t output_num_elements,
                     int64_t axes_num_elements, int64_t data_type,
                     int64_t keepdims, int64_t noop_with_empty_axes,
                     int64_t inner_size);

// Less operation wrapper (element-wise C = A < B). Output is bool (1 byte);
// `data_type` is the INPUT (comparison operand) type. Operand shapes are
// passed as 4D (N, C, H, W), left-padded with 1 by the compiler; ONNX
// multidirectional broadcast is materialised via hip_expand when an operand
// does not already match the output shape.
int wrap_less(RuntimeState *state, void *a, void *b, void *output, int64_t a_n,
              int64_t a_c, int64_t a_h, int64_t a_w, int64_t b_n, int64_t b_c,
              int64_t b_h, int64_t b_w, int64_t out_n, int64_t out_c,
              int64_t out_h, int64_t out_w, int64_t data_type);

// GatherND operation wrapper. data_shape has rank `data_rank`; indices has
// rank `indices_rank` with last dim `indices_inner = indices_shape[-1]`.
int wrap_gather_nd(RuntimeState *state, void *data, void *indices, void *output,
                   const int64_t *data_shape, int64_t data_rank,
                   const int64_t *indices_shape, int64_t indices_rank,
                   const int64_t *output_shape, int64_t output_rank,
                   int64_t batch_dims, int64_t data_type);

// Sign operation wrapper (element-wise sign(x)).
int wrap_sign(RuntimeState *state, void *input, void *output,
              int64_t num_elements, int64_t data_type);

// Mod operation wrapper (element-wise modulo / fmod).
//   fmod = 0  -> integer modulo (Python %); requires integer data_type
//   fmod = 1  -> C fmod         ; requires float data_type
// Operand shapes are passed as 4D (N, C, H, W), left-padded with 1 by the
// compiler; ONNX multidirectional broadcast is materialised via hip_expand
// when an operand does not already match the output shape.
int wrap_mod(RuntimeState *state, void *lhs, void *rhs, void *output,
             int64_t a_n, int64_t a_c, int64_t a_h, int64_t a_w, int64_t b_n,
             int64_t b_c, int64_t b_h, int64_t b_w, int64_t out_n,
             int64_t out_c, int64_t out_h, int64_t out_w, int64_t data_type,
             int64_t fmod);

// Slice operation wrapper (ONNX Slice native fallback).
//
// Today this is a stub: the OnnxToHip decompose pattern handles the common
// case (compile-time constant starts/ends/axes/steps with positive unit
// stride) by rewriting onnx.Slice to tensor.extract_slice, so this runtime
// entry is only called for non-constant-indices or negative-step Slices.
// The stub only logs its parameters and returns success — models that
// exercise it will produce incorrect Slice output but will still link and
// run end-to-end for IR-shape debugging.
//
// axes / steps may be nullptr when the corresponding optional input is absent.
// The original entry point is retained for cached bitcode and reads INT64
// indices. New code calls wrap_slice_typed, whose `index_type` is the shared
// element type of starts, ends, axes and steps (INT32 or INT64).
int wrap_slice(RuntimeState *state, void *data, void *starts, void *ends,
               void *axes, void *steps, void *output, const int64_t *data_shape,
               int64_t data_rank, const int64_t *output_shape,
               int64_t output_rank, int64_t starts_num_elements,
               int64_t axes_num_elements, int64_t steps_num_elements,
               int64_t data_type);
int wrap_slice_typed(RuntimeState *state, void *data, void *starts, void *ends,
                     void *axes, void *steps, void *output,
                     const int64_t *data_shape, int64_t data_rank,
                     const int64_t *output_shape, int64_t output_rank,
                     int64_t starts_num_elements, int64_t axes_num_elements,
                     int64_t steps_num_elements, int64_t data_type,
                     int64_t index_type);
// Slice with compile-time parameters: `starts` and `steps` are host arrays of
// length `rank` holding the resolved start and step of every axis, and
// `output_shape` is exact. Never reads device memory or syncs the stream.
int wrap_slice_static(RuntimeState *state, void *data, void *output,
                      const int64_t *data_shape, const int64_t *output_shape,
                      const int64_t *starts, const int64_t *steps, int64_t rank,
                      int64_t data_type);

// ScatterND: output = copy(data), then output[indices[i]] (reduction)
// updates[i].
//
// `reduction_id` encodes the ONNX `reduction` attribute as a small enum
// (must match ScatterNDOpLowering::reductionIdFromString):
//
//   0 = "none" (overwrite, default)
//   1 = "add"
//   2 = "mul"
//   3 = "min"
//   4 = "max"
//
// Today this is a stub: it only logs its parameters and returns success.
// The runtime is responsible (when implemented) for both the initial
// data -> output copy and the per-index scatter writes.
int wrap_scatter_nd(RuntimeState *state, void *data, void *indices,
                    void *updates, void *output, const int32_t *count_ptr,
                    const int64_t *data_shape, int64_t data_rank,
                    const int64_t *indices_shape, int64_t indices_rank,
                    const int64_t *updates_shape, int64_t updates_rank,
                    const int64_t *output_shape, int64_t output_rank,
                    int64_t reduction_id, int64_t data_type);

// hip.tensor_scatter over buffers viewed as [batch, outer, axis_size, inner]
// (updates: [batch, outer, update_len, inner]): output := data unless they
// share a buffer, then output[b, o, w, :] = updates[b, o, t, :] with
// w = offsets[b] + t (device int64 [batch], null = 0), modulo axis_size
// when `circular`. shape_mismatch is nonzero when a runtime dim of output,
// updates (outside the axis) or offsets differs from data; the call then
// fails, as it does when update_len > axis_size, or when data (unless it is
// output itself), updates or offsets overlaps output.
int wrap_tensor_scatter(RuntimeState *state, void *data, void *updates,
                        void *offsets, void *output, int64_t elem_bytes,
                        int64_t batch, int64_t outer, int64_t axis_size,
                        int64_t update_len, int64_t inner, int64_t circular,
                        int64_t shape_mismatch);

//===----------------------------------------------------------------------===//
// ONNX Loop Drivers
//===----------------------------------------------------------------------===//
//
// Body callback signature shared by both loop drivers. Emitted as a small
// trampoline LLVMFuncOp by the HipToLLVM lowering pass; one trampoline per
// `hip.loop`. The trampoline unpacks the descriptor-pointer arrays and
// invokes the outlined ONNX body function with its actual (variable-arity)
// positional memref-descriptor signature.
//
// Args:
//   state              : RuntimeState pointer.
//   iter_dev_ptr       : device int64_t holding the current iteration index.
//                        Driver writes the host iter value into this buffer
//                        each iter before calling the trampoline.
//   cond_dev_ptr       : device bool (i1, 1 byte) holding the current cond.
//                        Aliased between cond_in and cond_out -- the body
//                        reads it as cond_in and writes the next-iter cond
//                        in place. The driver re-reads it on the slow path
//                        to decide whether to continue.
//   loop_carried_descs : array of pointers to memref descriptors for each
//                        loop-carried slot. The trampoline passes the same
//                        descriptor for both the v_in and v_out positions
//                        of the body -- one buffer per slot, body reads-
//                        and-writes in place (safe under single-pass kernel
//                        semantics).
//   capture_descs      : array of pointers to memref descriptors for each
//                        captured value. Treated read-only by the body.
// Returns 0 on success, non-zero on body failure.
typedef int (*HipdnnEpLoopBodyFn)(RuntimeState *state, void *iter_dev_ptr,
                                  void *cond_dev_ptr, void **loop_carried_descs,
                                  void **capture_descs);

// Fast-path: counted loop. Selected by the HipToLLVM lowering when the
// outlining pass proves cond_out == cond_in (SSA-equality, i.e. the body's
// returned cond passes through unchanged). Skips per-iter D2H cond sync,
// which is the dominant cost in the slow path.
//
// Equivalent to `for (i = 0; i < max_trip_count; ++i) body(i)` -- the
// cheapest possible CPU-driven loop. Inspired by counted-loop hoisting in
// classic optimizing compilers; no analogue in ORT CUDA EP or MIGraphX
// (both always read cond_out every iter, even for trivially-counted loops).
int hipdnn_ep_run_counted_loop(RuntimeState *state, HipdnnEpLoopBodyFn body_fn,
                               int64_t max_trip_count, bool cond_init,
                               int32_t num_loop_carried, int32_t num_captures,
                               void **loop_carried_descs, void **capture_descs);

// Slow-path: dynamic-cond loop. Reads cond_out each iter via D2H sync
// (matches the behavior of ORT CUDA EP `LoopImpl::Execute` and MIGraphX
// `run_loop`). Used when the body's returned cond is the result of a body-
// internal computation rather than a passthrough of cond_in.
int hipdnn_ep_run_loop(RuntimeState *state, HipdnnEpLoopBodyFn body_fn,
                       int64_t max_trip_count, bool cond_init,
                       int32_t num_loop_carried, int32_t num_captures,
                       void **loop_carried_descs, void **capture_descs);

// ONNX Scan driver. Descriptor slicing is performed by the generated
// trampoline; the runtime only supplies the monotonically increasing
// iteration number and preserves stream submission order.
typedef int (*HipdnnEpScanBodyFn)(RuntimeState *state, int64_t iteration,
                                  void **state_descs, void **scan_input_descs,
                                  void **capture_descs,
                                  void **scan_output_descs);

int hipdnn_ep_run_scan(RuntimeState *state, HipdnnEpScanBodyFn body_fn,
                       int64_t trip_count, void **state_descs,
                       void **scan_input_descs, void **capture_descs,
                       void **scan_output_descs);

// ONNX If driver. Dispatches to exactly one of the two branch trampolines
// based on `cond`. Each trampoline writes branch outputs into the shared
// `output_descs` buffers (DPS / out-param ABI).
typedef int (*HipdnnEpIfBranchFn)(RuntimeState *state, void **output_descs,
                                  void **capture_descs);

int hipdnn_ep_run_if(RuntimeState *state, bool cond, HipdnnEpIfBranchFn then_fn,
                     HipdnnEpIfBranchFn else_fn, int32_t num_outputs,
                     int32_t num_captures, void **output_descs,
                     void **capture_descs);

//===----------------------------------------------------------------------===//
// Low-Level HIP Wrappers
//===----------------------------------------------------------------------===//

// HIP memory allocation wrapper with error handling
int wrap_hipMalloc(void **ptr, int64_t size);

// HIP memory free wrapper with error handling
int wrap_hipFree(void *ptr);

// HIP memory copy host-to-device wrapper
int wrap_hipMemcpyH2D(void *dst, const void *src, int64_t size, void *stream);

// HIP memory copy device-to-host wrapper
int wrap_hipMemcpyD2H(void *dst, const void *src, int64_t size, void *stream);

// HIP stream synchronization wrapper
int wrap_hipStreamSynchronize(void *stream);

#ifdef __cplusplus
}
#endif

#endif // HIP_EP_RUNTIME_H
