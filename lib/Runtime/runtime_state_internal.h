/*
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 * Licensed under the MIT License.
 */

//===- runtime_state_internal.h - RuntimeState Internal Definition -------===//
//
// INTERNAL HEADER - Not part of public API
//
// This header defines the internal structure of RuntimeState.
// Only runtime implementation files should include this header.
//
// Public interface uses opaque pointer (see hipdnn_ep_runtime.h).
//
//===----------------------------------------------------------------------===//

#ifndef HIPDNN_EP_RUNTIME_STATE_INTERNAL_H
#define HIPDNN_EP_RUNTIME_STATE_INTERNAL_H

#include "runtime_types.h"
// For hipdnn_output_allocator_t (the output_allocator field below). Acyclic:
// hipdnn_ep_runtime.h only forward-declares RuntimeState; it does not include
// this internal header.
#include "hipdnn_ep_runtime.h"
// For `struct OpState` (the op_states array element type below). op_state.h is
// layout-agnostic (it only forward-declares RuntimeState), so including it here
// is acyclic.
#include "op_state.h"

struct DiskConstant {
  const uint8_t *data; // table start inside the read-only file `view`
  void *view;
  size_t view_size;
  int64_t size;
  char *path; // the mapped file, owned
  int64_t file_offset;
};

// Copies the rows of disk-resident constant `constant_index` selected by device
// `indices` into device `dst`, in index order, and synchronizes state->stream.
// Negative indices wrap; an out-of-range index yields a zero row.
int hipdnn_ep_disk_constant_gather_rows(RuntimeState *state,
                                        int64_t constant_index,
                                        const void *indices,
                                        int64_t num_indices,
                                        int64_t index_bytes, int64_t num_rows,
                                        int64_t row_bytes, void *dst);

// Host value of a qsa SparseAttentionIndexer's device int32
// past_sequence_length. The first read of `ptr` in a Compute waits on the copy
// begin_compute issued when `ptr` is the previous Compute's pointer, and
// otherwise copies it to the host and synchronizes `stream`; later reads,
// including the paired DynamicSparseAttention's, hit sai_past_len_cached_*.
bool hipdnn_ep_read_past_sequence_length(RuntimeState *state, void *stream,
                                         const void *ptr, int64_t *out);

// Copies the 4-byte device input at `ptr` to pinned memory on the session
// stream while it is still empty (called for each such input at the start of
// a Compute); hipdnn_ep_read_past_sequence_length then waits on that copy
// instead of draining the layers queued before its read.
void hipdnn_ep_prefetch_scalar_input(RuntimeState *state, const void *ptr);

// The head of a GEMV's weights and scales for a short kernel to read ahead.
// Decode runs the same ops in the same order every step, so the GEMV that
// followed a short kernel last Compute follows it again. The pointers are
// model constants, valid for the session, so a stale hint costs one useless
// read and never a wrong result.
struct PrefetchHint {
  const void *w;
  int64_t w_bytes;
  const void *s;
  int64_t s_bytes;
};

// Called by a short kernel's wrapper on every call: returns the hint recorded
// for its position (empty when there is none or HIPDNN_EP_PREFETCH_KB=0).
PrefetchHint hipdnn_ep_prefetch_take(RuntimeState *state);

// Called by a GEMV's wrapper: records its weights (w_total / s_total bytes in
// all) for the short kernel taken just before it, capped at the budget.
void hipdnn_ep_prefetch_note(RuntimeState *state, const void *w,
                             int64_t w_total, const void *s, int64_t s_total);

// Internal runtime state structure
// This struct is opaque to generated code (passed as void*)
struct RuntimeState {
  hipStream_t stream;
  hipblasLtHandle_t hipblas_handle;

  // Single allocation holding all constants as one blob.
  // gpu_constants[i] points into gpu_constants_blob at the offset stored in
  // ConstantInfo, so only one allocation/copy is needed at init time.
  // Always hipMalloc (VRAM) for both dGPU and iGPU.
  void *gpu_constants_blob;
  size_t gpu_constants_blob_size;
  void **gpu_constants;
  size_t num_constants;

  // Indexed like gpu_constants; null when no constant is disk-resident.
  // Entry i has a non-null data exactly when ConstantInfo[i].disk_resident,
  // and then gpu_constants[i] is null.
  DiskConstant *disk_constants;
  void *disk_gather_staging; // hipHostMalloc'd, grown on demand
  size_t disk_gather_staging_size;

  // Memory pooling support — multi-domain.
  //
  // hip-pool-allocs partitions a function's pooled allocs into independent
  // dominance domains; each domain owns one contiguous GPU pool that grows on
  // demand. Domain 0 carries the legacy single-pool semantics (eagerly sized
  // by hipdnn_ep_pool_init using static offsets) so single-domain models are
  // bit-identical to the pre-multi-domain runtime. Domains 1..N start empty
  // and grow lazily on the first hipdnn_ep_get_pool_base(state, domain_id, ...)
  // call.
  //
  // The per-domain pool arrays are themselves grown on demand: there is no
  // compile-time cap on the domain count. pool_base/pool_size are heap arrays
  // of num_pool_domains entries, reallocated (zero-filling new slots) the first
  // time a higher domain_id is observed — by hipdnn_ep_get_pool_base for the
  // lazy domains and by hipdnn_ep_pool_init for domain 0. Every domain_id is
  // first seen on the cold first inference, so num_pool_domains stabilises
  // after that and no further array realloc happens at steady state — mirroring
  // the grow-on-demand contract of the individual pools. realloc-move is safe
  // because nothing caches &pool_base[i] across calls; pool_base[domain_id] is
  // re-derived from state on every access.
  int num_pool_domains; // Number of slots currently allocated in the arrays
  void **pool_base;     // [num_pool_domains] per-domain GPU pool base ptrs
  size_t *pool_size;    // [num_pool_domains] per-domain pool size in bytes
  // Outlined Scan bodies are independently pool-planned functions whose
  // domain ids also start at zero. Keep a separate cached domain set while a
  // body runs so its temporaries cannot overwrite parent-function captures.
  int num_scan_pool_domains;
  void **scan_pool_base;
  size_t *scan_pool_size;
  bool scan_pool_active;
  size_t *buffer_offsets; // Offsets for static buffers in domain 0
  size_t num_buffers;     // Static buffer count in domain 0

  // Shared workspace for operator temp buffers (MatMul GEMM ws, GQA pipeline).
  // Lazily grown via hipdnn_ep_state_ensure_workspace(); never shrinks.
  void *workspace;
  size_t workspace_size;

  // Host-mapped scratch buffer for tiny host-fed scalars routed away from the
  // GPU pool by hip-materialize-host-scalars.
  // hipHostMalloc(hipHostMallocMapped): host-writable AND GPU-readable.
  // Grow-on-demand via hipdnn_ep_get_host_scratch_base(); never shrinks.
  // hipHostFree'd in cleanup. Why: on some targets the regular GPU pool is
  // real device memory; host stores into it SEGV. Other targets silently
  // worked because hipMalloc returned UMA-mapped host memory there, masking
  // the bug.
  void *host_scratch_base;
  size_t host_scratch_size;

  // Output allocator installed by the EP before inference_compute via
  // hipdnn_ep_set_output_allocator. hipdnn_ep_alloc_output forwards to
  // allocate(self, ...). Borrowed: `self` is EP-owned, never freed here.
  // allocate == nullptr means no allocator has been installed yet;
  // zero-initialized in initialize_state_handles.
  hipdnn_output_allocator_t output_allocator;

  // Per-session scratch buffer for wrap_qmoe transient device buffers
  // (expert_indices, expert_weights, gather_buf, fc1_buf, act_buf, fc2_buf,
  // token_ids, token_wts -- 8 sub-buffers laid out at fixed offsets).
  //
  // Why this exists: pre-cache wrap_qmoe issued 8 hipMalloc + 8 hipFree per
  // call, every layer, every inference. On 24-layer gpt-oss-20b that's 192
  // mallocs + 192 frees per token; HIP's hipMalloc takes ~50 us each on
  // Windows, so the storm cost ~10-12 ms/token and bottlenecked decode TPS to
  // roughly half the Vulkan baseline on the same hardware.
  //
  // Layout policy: one contiguous buffer sized to fit ALL sub-buffers for the
  // largest (num_tokens, hidden, inter, k, num_experts, elem) shape ever seen
  // by this session. Sub-buffer offsets recomputed per-call (cheap arithmetic);
  // the buffer itself grows on demand via hipdnn_ep_state_ensure_qmoe_scratch
  // and never shrinks (mirrors the `workspace` field's policy). Shared by all
  // qmoe instances in the session: safe because the HIP stream is serialised,
  // so the next qmoe launches only after the previous one's kernels finish.
  //
  // Pinned host mirror is needed for the 24-bytes-per-layer D2H readback of
  // expert routing decisions (still required at decode pre-Phase-2). hipHost-
  // Malloc'd once with hipHostMallocDefault; reused across calls without sync.
  void *qmoe_scratch;
  size_t qmoe_scratch_size;
  void *qmoe_host_scratch; // pinned host mirror for D2H of expert idx/weights
  size_t qmoe_host_scratch_size;

  // Per-session scratch for wrap_qmoe_amd (com.amd QMoE / LatentMoE)
  // transient buffers. Deliberately a SEPARATE field from
  // qmoe_scratch above -- the two ops are independent pipelines (see
  // lib/Runtime/real/qmoe_amd.cpp) and must not share a buffer, so growing
  // one never invalidates offsets computed for the other. Same grow-on-
  // demand, never-shrink policy as qmoe_scratch; freed in
  // hipdnn_ep_state_cleanup.
  void *qmoe_amd_scratch;
  size_t qmoe_amd_scratch_size;
  void *qmoe_amd_host_scratch; // pinned host mirror for D2H of expert counts
  size_t qmoe_amd_host_scratch_size;

  // Per-session convolution workspace: the split-K partial sums of hip_conv
  // (wrap_conv hands the kernel an allocation callback over it).
  // hip_conv_transpose needs none. Same grow-on-demand policy as qmoe_scratch
  // above: lazily allocated on first use, never shrinks, freed in
  // hipdnn_ep_state_cleanup.
  void *conv_scratch;
  size_t conv_scratch_size;

  // Per-session scratch for wrap_qlpnormalization. One contiguous device
  // buffer holds the dequantized input, RMS output, normalization scale, and
  // Q/DQ scalar parameters. Shared by all qlpnormalization instances because
  // they execute on the same serial stream. Grows on demand, never shrinks,
  // and is released at session teardown.
  void *qlpnormalization_scratch;
  size_t qlpnormalization_scratch_size;

  // Per-session scratch for wrap_qsigmoid (f32 workspace + Q/DQ scalars).
  // Same grow-on-demand / never-shrink policy as conv_scratch; lazily
  // allocated on first call, freed in hipdnn_ep_state_cleanup. Single-buffer
  // reuse is safe because the HIP stream is serialised.
  void *qsigmoid_scratch;
  size_t qsigmoid_scratch_size;

  // Per-session scratch for the W4A8 dp4a matmul_nbits decode path
  // (hip_matmul_nbits_dp4a). One contiguous device buffer holding the
  // per-token quantized activation (int8, K bytes, nibble-deinterleaved) plus
  // the per-group activation scales (float, ceil(K/block_size)). Same
  // grow-on-demand / never-shrink policy as conv_scratch; lazily allocated on
  // first dp4a call, freed in hipdnn_ep_state_cleanup. Single-buffer reuse is
  // safe because the HIP stream is serialised (the next matmul_nbits only
  // launches after the previous dp4a gemv has consumed the quantized row).
  void *matmul_dp4a_scratch;
  size_t matmul_dp4a_scratch_size;

  // Per-session scratch for hip.matmul_nbits_group's multi-row path: holds the
  // up projection that the SiLU epilogue combines with the gate. Same policy as
  // matmul_dp4a_scratch. Kept apart from it because the per-segment matmuls
  // that fill it use matmul_dp4a_scratch themselves.
  void *matmul_group_scratch;
  size_t matmul_group_scratch_size;

  // Per-session scratch for split-row ReduceSum/ReduceMean: fp32 partial sums,
  // one per (output row, chunk), written by the first pass and combined by the
  // second. Same grow-on-demand / never-shrink policy as conv_scratch; freed in
  // hipdnn_ep_state_cleanup. One buffer serves every reduce because the HIP
  // stream is serialised. A per-call device_alloc/device_free pair would not
  // do: returning an arena block synchronizes the device.
  void *reduce_scratch;
  size_t reduce_scratch_size;

  // Per-session scratch for the linear-attention chunk-parallel gated_delta
  // prefill (hip_linear_attention_prefill_chunked). One contiguous device
  // buffer holding the per-(head,chunk) Uloc/W/rlast/alast tiles and the
  // chunk-start states for one window of the sequence, plus the cross-window
  // carry of the recurrent state. Sized by the window rather than by seq_len,
  // so it stops growing once the sequence exceeds one window. Same
  // grow-on-demand / never-shrink policy as conv_scratch; lazily allocated on
  // first prefill, freed in hipdnn_ep_state_cleanup. Single-buffer reuse is
  // safe because the HIP stream is serialised (the three prefill passes consume
  // it before the next linear-attention layer launches). Replaces a
  // process-static buffer so the footprint is bounded to the session and
  // released on teardown.
  void *la_scratch;
  size_t la_scratch_size;

  // Per-session scratch for hip_paged_attention: int32 metadata staging plus
  // the key-range slice partials of the attention kernels. Same grow-on-demand
  // / never-shrink policy as la_scratch; freed in hipdnn_ep_state_cleanup. One
  // buffer serves every attention layer because the HIP stream is serialised.
  void *paged_attention_scratch;
  size_t paged_attention_scratch_size;
  // Small stream-completed metadata mirror; tensors remain in device memory.
  void *paged_attention_info_host;
  void *paged_attention_info_device;

  // Gate tensor of wrap_matmul_nbits_hc_pre_mix's unfused path ([M, N] of the
  // MatMulNBits it would otherwise keep in registers). Grown on demand, never
  // shrunk, freed in hipdnn_ep_state_cleanup.
  void *hc_gate_scratch;
  size_t hc_gate_scratch_size;

  // NOTE: the GQA GEMM descriptor cache (GqaGemmCache) formerly lived here as
  // gqa_gemm_cache. It is now per-op-instance: each gqa instance owns one in
  // its GqaState op-state slot (see op_states below and
  // docs/design/op-state-slots-design.md), so concurrent sessions (and
  // distinct GQA layers) no longer share one descriptor map.

  // NOTE: the MultiHeadAttention GEMM descriptor cache (MhaGemmCache) formerly
  // lived here as mha_gemm_cache. It is now per-op-instance: each
  // multi_head_attention instance owns one in its MhaState op-state slot (see
  // op_states below and docs/design/op-state-slots-design.md).

  // NOTE: the CausalConvWithState descriptor + algorithm cache
  // (CausalConvCache) formerly lived here as causal_conv_cache, then moved to
  // a per-op-instance CausalConvState op-state slot. It no longer exists at
  // all: the op runs entirely on custom kernels. See
  // docs/design/op-state-slots-design.md.

  // Asym zero_points unpack cache (ZpUnpackCache*) used by wrap_qmoe.
  //
  // The asym AWQ path stores zero_points as packed nibbles [N, ceil(K/bs/2)].
  // Two unpacked layouts are needed (u8 [N, K/bs] for GEMV/naive, fp16 for
  // WMMA/col-major GEMV M>1), and naively the unpack kernel is launched on
  // every call. Since zero_points points into the model constants blob (stable
  // for the session lifetime), we cache the unpacked buffer per input pointer.
  // Lazily created on first asym call. Freed in hipdnn_ep_state_cleanup via
  // hipdnn_ep_zp_unpack_cache_destroy.
  //
  // NOTE: matmul_nbits no longer uses this shared cache -- it owns a
  // per-instance ZpUnpackCache in its MatmulNbitsState op-state slot. This
  // field is therefore qmoe-owned.
  void *zp_unpack_cache;

  // Per-operator profiling state (OpProfileState*, gated on HIPDNN_EP_PERF).
  // Allocated in state_init, freed in state_cleanup.
  void *op_profile;

  // Session-owned GQA offline performance policy (GqaAutotunePolicy*).
  // Loaded once from gqa_autotune.fb through the EP FileSystem. The concrete
  // type lives in Kernels/hip/autotune/gqa/gqa_autotune.cpp to keep this
  // ABI-facing struct opaque.
  void *gqa_autotune_policy;

  // Session-scoped EP provider options, copied out of the init config so they
  // outlive it (std::unordered_map<std::string, std::string>*). Read through
  // hipdnn_ep_runtime_get_provider_option.
  void *provider_options;

  // Error flag used by kernels to report runtime-invalid inputs.
  // 0 = no error, non-zero = error code (currently -1).
  // device_error_flag is what kernels write. When host_error_flag is non-null
  // the flag lives in host-mapped coherent memory and device_error_flag is its
  // device alias: the host resets and reads it with plain loads/stores around
  // the end-of-graph stream sync, so no per-inference memset, copy, or extra
  // synchronization is queued for it. Otherwise it is device memory.
  int *device_error_flag;
  int *host_error_flag;
  // Set when hipdnn_ep_state_reset_error_flag clears the host-mapped flag and
  // cleared by the hipdnn_ep_stream_sync that completes. Still set at the next
  // reset means the previous inference returned without a completed sync, so
  // its kernels may still write the flag; that reset drains the stream first.
  bool pending_sync;

  // Per-Compute() cache for seqlens_k_val (decode hot path).
  //
  // Decode runs 32 GQA layers per token, all reading the same seqlens_k
  // from device memory. The decomposed-path readback in gqa.cpp issues a
  // hipMemcpyAsync(D2H) + hipStreamSynchronize per layer (31 redundant
  // pipeline stalls, tens of ms per token on long-context decode). The cache
  // is on by default
  // (HIPDNN_EP_GQA_CACHE_SEQLENS=1, set to 0 to disable): the first GQA
  // in a forward pass populates the cache and the remaining 31 layers
  // reuse it.
  //
  // Invalidated by hipdnn_ep_runtime_begin_compute() at the start of each
  // Compute(), called from the EP-side MlirCustomOp::Compute() entry.
  // If the symbol is not exported (older per-model bitcode), invalidation
  // does not happen and the cache is unsafe -- the EP logs a warning at
  // session creation and the user must set HIPDNN_EP_GQA_CACHE_SEQLENS=0.
  bool seqlens_k_cached_valid;
  int32_t seqlens_k_cached_val;
  const void *seqlens_k_cached_ptr;

  // SparseAttentionIndexer past_sequence_length, same lifetime as above.
  bool sai_past_len_cached_valid;
  int32_t sai_past_len_cached_val;
  const void *sai_past_len_cached_ptr;
  // The past_sequence_length pointer of the previous Compute. Graph inputs are
  // final when Compute starts, so begin_compute copies that pointer's value
  // to pinned sai_past_len_host while the stream is still empty; the first
  // read waits on sai_past_len_event instead of draining the layers queued
  // before it. A read of any other pointer takes the synchronous path.
  const void *sai_past_len_prefetch_ptr;
  int32_t *sai_past_len_host;
  hipEvent_t sai_past_len_event;
  bool sai_past_len_prefetched;
  // 4-byte graph inputs read ahead by prepare_input on this Compute's
  // pointers (hipdnn_ep_prefetch_scalar_input), for frontends that hand over
  // a new device buffer every call so the pointer above never matches.
  // scalar_input_host is pinned, kScalarInputSlots int32s.
  static constexpr int kScalarInputSlots = 4;
  const void *scalar_input_ptr[kScalarInputSlots];
  hipEvent_t scalar_input_event[kScalarInputSlots];
  int32_t *scalar_input_host;
  int scalar_input_count; // slots filled in this Compute

  // Weight prefetch hints (hipdnn_ep_prefetch_take / _note): entry i is the
  // GEMV that followed the i-th short kernel of the previous Compute.
  // malloc'd, grown on demand, freed in cleanup.
  struct PrefetchHint *prefetch_hints;
  uint32_t prefetch_hint_cap;
  uint32_t prefetch_seq;    // short kernels so far in this Compute
  int32_t prefetch_pending; // seq of the last one no GEMV has claimed, or -1

  // ONNX Loop driver state. Lazily allocated by hipdnn_ep_run_counted_loop /
  // hipdnn_ep_run_loop on first call; freed in hipdnn_ep_state_cleanup.
  //
  // iter -- stream-ordered per-iter update model:
  //   * `loop_iter_cpu_buf` is a pinned host array of int64 indexed by iter
  //     number (capacity grows on demand to max trip count seen so far).
  //     New tail entries are initialized to their own index on grow, then
  //     never written again -- the values 0,1,2,... are static.
  //   * `loop_iter_dev` is a real device buffer (hipMalloc) of a single
  //     int64; the body's `iter` memref descriptor points here.
  //   * Each iter does `hipMemcpyAsync(loop_iter_dev, &cpu_buf[i], 8, H2D,
  //     stream)` immediately before launching the body. Both ops are on
  //     the same stream, so the body kernel for iter i sees the value 'i'
  //     placed by the matching memcpy. Stream-ordered, no per-iter sync
  //     on the CPU side, no host-store-vs-kernel-launch race.
  //
  // The previous design used hipHostMalloc(hipHostMallocMapped) so a plain
  // host store + atomic_thread_fence(release) could "publish" the iter value
  // to the GPU. That works only if you also flush the entire pipeline
  // before reusing the buffer for the next iter -- HIP does NOT order plain
  // host stores against later stream submissions, so without a sync the
  // GPU sees whatever value is in the mapped page when the launched kernel
  // actually runs (typically the last host store = M-1 for all iters).
  // Switching to a stream-ordered hipMemcpyAsync from a per-iter slot
  // restores correctness with negligible perf cost (~1-2 µs / iter
  // memcpy enqueue, vs ~50-200 µs / hipStreamSynchronize).
  //
  // cond -- still host-mapped:
  //   * Host writes cond_init exactly once before the loop starts; the GPU
  //     reads cond_in on first iter, writes cond_out at end of each iter.
  //     The dynamic path then records `loop_event` on the stream and
  //     hipEventSynchronizes before reading loop_cond_host -- the event
  //     sync serialises kernel completion vs the next host read, so there
  //     is no iter-update race for cond.
  //
  // `loop_event` is reused across iters (hipEventCreateWithFlags +
  // hipEventDisableTiming -- we don't need timestamps, just synchronization)
  // to avoid hipEventCreate/Destroy per iter.
  //
  // Sharing one device iter slot per state is safe for non-nested Loops
  // only -- nested Loops would race on the inner driver overwriting the
  // outer's iter while the outer body still expects to read its own iter
  // after the inner returns. OnnxLoopOutlinePass walks each onnx.Loop
  // body for an inner onnx.Loop and emits a two-location error before
  // outlining runs, so any nested case is rejected at compile time.
  // A future P-extension can replace the single buffer with a small
  // per-depth stack and lift the constraint.
  void *loop_iter_cpu_buf; // hipHostMalloc(default)-allocated, int64[capacity]
  size_t loop_iter_capacity; // current size of loop_iter_cpu_buf (in int64s)
  void *loop_iter_dev;       // hipMalloc'd, sizeof(int64), passed to body
  void *loop_cond_host;      // hipHostMalloc-allocated, host-side view (int8*)
  void
      *loop_cond_dev; // hipHostGetDevicePointer(loop_cond_host), passed to body
  void *loop_event;   // hipEvent_t cast to void*; reused for cond-readback sync

  // Per-op state slots (see docs/design/op-state-slots-design.md). One entry
  // per stateful op instance, sized by --assign-op-state-slots and constructed
  // by the generated @hipdnn_ep_op_states_init_fn during inference_init. Each
  // entry's concrete type derives from OpState; cleanup walks the array calling
  // each object's `deletor`, so teardown needs no per-type knowledge. Managed
  // by hipdnn_ep_op_states_alloc / _set / _get in op_state.cpp.
  OpState **op_states;
  int num_op_states;

  // Per-session scratch for the fp32-activation + INT8-KV GQA adapter.
  // Appended to preserve every pre-existing RuntimeState field offset.
  // Fused GQA kernels are fp16-only; a W4A32 export therefore casts packed
  // QKV, RoPE tables, and the fused output through this buffer every call
  // (no table cache yet). Grow-on-demand, never shrinks, freed in cleanup.
  // GQA layers share the allocation safely because one HIP stream serialises
  // their casts and fused kernels.
  void *gqa_fp32_adapter_scratch;
  size_t gqa_fp32_adapter_scratch_size;

  // TransientArena (hipdnn_ep_runtime_state.cpp), reserved right after the
  // constants blob so the weights keep placement priority over it; null when
  // the session runs without an arena.
  void *transient_arena;

  // Per-session scratch for hip.mla_attention (expanded K/V for prefill, the
  // latent-space query and output for decode). Grow-on-demand, freed in
  // cleanup; shared by every layer because one stream serialises them.
  void *mla_scratch;
  size_t mla_scratch_size;
  // int32 seqlens_k [kv_seqlens_cap] derived from the kv_seqlen operand of
  // hip.gqa_cached / hip.mla_attention. Kept apart from mla_scratch so its
  // address is stable across layers: the per-Compute seqlens_k cache is keyed
  // on it.
  void *kv_seqlens;
  int64_t kv_seqlens_cap;

  // QMoE expert slot cache (real/qmoe_expert_cache.cpp), created by the first
  // offloaded wrap_qmoe. Cleanup calls the destroy hook it installs, before the
  // disk-resident views go away. A failed create or node registration is
  // latched so later calls do not retry it.
  void *qmoe_expert_cache;
  void (*qmoe_expert_cache_destroy)(RuntimeState *state);
  bool qmoe_expert_cache_failed;
};

// Every session-owned device transient (pools, workspace, op scratch) must be
// allocated and freed through these, never with raw hipMalloc/hipFree, so it
// is served from the transient arena when one exists and has room. Both keep
// hipMalloc/hipFree semantics, including the device synchronization on free.
// The QMoE expert slot pools and resident tables live for the whole session
// and are hipMalloc'd directly, not through these.
hipError_t hipdnn_ep_state_device_alloc(RuntimeState *state, void **ptr,
                                        size_t size);
hipError_t hipdnn_ep_state_device_free(RuntimeState *state, void *ptr);

#endif // HIPDNN_EP_RUNTIME_STATE_INTERNAL_H
