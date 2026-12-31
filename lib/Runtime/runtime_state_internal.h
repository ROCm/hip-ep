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

#include <atomic>

struct DiskConstant {
  // `data` is the table start inside `view`, a read-only map of the table's
  // file range. Both are null until the first gather of the table.
  const uint8_t *data;
  void *view;
  size_t view_size;
  int64_t size;
  char *path; // owned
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
// past_sequence_length. The first read of `ptr` in a Compute copies it to the
// host and synchronizes `stream`; later reads, including the paired
// DynamicSparseAttention's, hit sai_past_len_cached_*.
bool hipdnn_ep_read_past_sequence_length(RuntimeState *state, void *stream,
                                         const void *ptr, int64_t *out);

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
  // Entry i has a non-null path exactly when ConstantInfo[i].disk_resident,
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

  // Shared device workspace for stream-ordered operators (MatMul, GQA,
  // com.microsoft QMoE). Views expire at the next workspace use; a nested
  // operation must not reuse or grow the buffer while they are live.
  void *workspace;
  size_t workspace_size;
  // Size of the last hipdnn_ep_state_ensure_workspace request that could not
  // be allocated; 0 after one that succeeds.
  size_t workspace_unmet;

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

  void *qmoe_host_scratch; // pinned host mirror for D2H of expert idx/weights
  size_t qmoe_host_scratch_size;

  // com.amd QMoE / LatentMoE keeps its own scratch, independent of the
  // shared workspace used by com.microsoft QMoE.
  void *qmoe_amd_scratch;
  size_t qmoe_amd_scratch_size;
  void *qmoe_amd_host_scratch; // pinned host mirror for D2H of expert counts
  size_t qmoe_amd_host_scratch_size;

  // Per-session convolution workspace: the split-K partial sums of hip_conv
  // (wrap_conv hands the kernel an allocation callback over it).
  // hip_conv_transpose needs none. Same grow-on-demand policy as workspace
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
  // The side stream weight prefetches run on (wrap_prefetch), each after an
  // event of the state's stream from a small ring: created on first use,
  // destroyed in hipdnn_ep_state_cleanup.
  hipStream_t prefetch_stream;
  hipEvent_t prefetch_events[4];
  int prefetch_event_next;

  void *qsigmoid_scratch;
  size_t qsigmoid_scratch_size;

  // Per-session counters the K-quant decode products quantizing their own
  // outputs keep, one a Q8_1 block (hipdnn_ep_state_get_q8_block_counters):
  // zeroed when allocated, left zero by every kernel that uses them. Grows,
  // never shrinks; freed in hipdnn_ep_state_cleanup.
  void *q8_block_counters;
  size_t q8_block_counters_size;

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

  bool defer_completion;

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
  // disk-resident views go away.
  void *qmoe_expert_cache;
  void (*qmoe_expert_cache_destroy)(RuntimeState *state);
  // Set by a layout or constant error, which no later call can fix. Running
  // out of device memory while building the cache does not set it.
  bool qmoe_expert_cache_failed;
  bool qmoe_expert_cache_resident_oom;
  // Installed by a slot cache. Frees expert slots so that a device charge or
  // allocation of `bytes` can be retried; returns the bytes freed, 0 when
  // nothing more can be freed. Synchronizes the state stream.
  size_t (*qmoe_expert_cache_reclaim)(RuntimeState *state, size_t bytes);
  // Set when the last hip-qmoe-next-router guess ran, and read and cleared by
  // the offloaded wrap_qmoe it feeds: a skipped guess leaves its logits
  // unwritten.
  bool qmoe_guess_ready;
  bool qmoe_expert_cache_busy;

  // KV mirror (real/kv_mirror.cpp). The table is borrowed from the caller and
  // set only for the duration of one inference_compute; the events and the
  // copy worker thread are created on first use and freed by the destroy hook.
  const void *kv_mirror_table;
  void *kv_mirror;
  void (*kv_mirror_destroy)(RuntimeState *state);
  // The mirror's copy stream, created right after `stream` when the session
  // has the provider option kv_mirror=1, so that HIP's round-robin assignment
  // puts it on a different hardware queue (a copy stream created later can
  // share the compute stream's queue, and then its event-wait barriers delay
  // kernel dispatch). Null otherwise, and the mirror stays off. Destroyed with
  // the state, after the mirror.
  hipStream_t kv_mirror_stream;

  // Bytes charged to the device budget per live hipdnn_ep_state_device_alloc
  // allocation that is not an arena block; null until the first one.
  void *device_charges;

  // Per-session scratch for wrap_linear_attention mixed-type paths that widen
  // the per-token tensors to the state type (prefill). The widened copies cover
  // one block of tokens at a time, so the size is bounded whatever the prompt
  // length. Grow-on-demand, never shrinks, freed in cleanup; one stream
  // serialises every user.
  void *la_mixed_scratch;
  size_t la_mixed_scratch_size;

  // Per-session scratch holding the materialized gate prologue (decay, beta)
  // for wrap_linear_attention gate-prologue paths that cannot apply it on the
  // fly. Same growth and lifetime policy as la_mixed_scratch.
  void *la_gate_scratch;
  size_t la_gate_scratch_size;

  // Set by the first hipdnn_ep_state_igpu_shared_headroom. The sizes of the
  // shared segment and the carve-out stay 0 unless the device is an integrated
  // GPU under Windows, and igpu_usage_query is its open query on their usage.
  bool igpu_probed;
  size_t igpu_shared_bytes;
  size_t igpu_carve_out_bytes;
  void *igpu_usage_query;
  // An allocation of this state went to the shared segment. HIP can then place
  // requests there even when the carve-out has room for them, until carve-out
  // memory is freed.
  bool igpu_spilled;

  // [num_declared_pools] bytes each of the graph's pool domains can reach in
  // the current inference; 0 when undeclared. Sized apart from pool_size,
  // which a running Scan body swaps for its own domains.
  int num_declared_pools;
  size_t *pool_declared;
  // Declared bytes not allocated yet; null until the first declaration. Atomic
  // because the QMoE pin thread reads it while the stream thread allocates
  // pools, and held by pointer to keep this struct copyable.
  std::atomic<size_t> *pending_pool_bytes;
};

// Device bytes the graph's pools can still ask for in the current inference,
// from the bounds hip.declare_pool gave at its start. A caller that compares
// it with free memory must read it first: a pool allocated in between is then
// counted twice instead of not at all.
size_t hipdnn_ep_state_pending_pool_bytes(const RuntimeState *state);

// Bytes the shared system memory segment of the state's device can still take
// when it is an integrated GPU under Windows; -1 otherwise. That segment holds
// pinned host memory and the device allocations past the carve-out, and
// filling it fails kernels and copies with hipErrorLaunchFailure instead of
// failing the allocation. The first call probes the device and must not race
// with another call.
int64_t hipdnn_ep_state_igpu_shared_headroom(RuntimeState *state);

// Largest request that hipMalloc is expected to place in the carve-out of the
// state's integrated GPU; 0 when that cannot be expected or is unknown.
// Allocations that rely on it must go through hipdnn_ep_state_igpu_malloc.
int64_t hipdnn_ep_state_igpu_carve_out_room(RuntimeState *state);

// hipMalloc that notes when an integrated GPU places the allocation in the
// shared segment. For a state with a slot cache, one that is seen to overfill
// the segment is reported as hipErrorLaunchFailure and must not be retried:
// later HIP calls fail with that error, whatever is freed. Plain hipMalloc
// before the first hipdnn_ep_state_igpu_shared_headroom and on other devices.
hipError_t hipdnn_ep_state_igpu_malloc(RuntimeState *state, void **ptr,
                                       size_t bytes);

// hipFree that lets the state use an integrated GPU's carve-out again when it
// lowers the carve-out usage. HIP can keep the freed memory cached, in which
// case the usage stays and nothing changes.
hipError_t hipdnn_ep_state_igpu_free(RuntimeState *state, void *ptr);

// Every session-owned device transient (pools, workspace, op scratch) must be
// allocated and freed through these, never with raw hipMalloc/hipFree, so it
// is served from the transient arena when one exists and has room, and charged
// to the process-wide device budget otherwise. Both keep hipMalloc/hipFree
// semantics, including the device synchronization on free; alloc returns
// hipErrorOutOfMemory without allocating when the budget refuses the charge.
// Before failing, alloc reclaims QMoE expert slots and retries.
// The QMoE expert slot pools and resident tables are hipMalloc'd directly and
// charge the budget themselves; reclaim may free and rebuild the slot pools.
hipError_t hipdnn_ep_state_device_alloc(RuntimeState *state, void **ptr,
                                        size_t size);
hipError_t hipdnn_ep_state_device_free(RuntimeState *state, void *ptr);

// Charge / return device bytes against the process-wide budget
// (residency_budget.h) for buffers allocated with raw hipMalloc. Reserve BEFORE
// the allocation and release exactly the bytes that were allocated.
// reserve_device_bytes returns false when the charge would exceed a configured
// budget even after reclaiming QMoE expert slots, in which case nothing was
// charged and the caller must not allocate. With an unlimited budget it only
// accounts.
bool hipdnn_ep_state_reserve_device_bytes(RuntimeState *state, size_t bytes);
void hipdnn_ep_state_release_device_bytes(size_t bytes);

#endif // HIPDNN_EP_RUNTIME_STATE_INTERNAL_H
