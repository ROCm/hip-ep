<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Weight Residency Design

**Date:** 2026-12-08
**Document Type:** Architecture
**Status:** Draft
**Related:** [constant-handling-design.md](constant-handling-design.md), [compiler-runtime-contract.md](compiler-runtime-contract.md), [pool-allocs-memory-planning.md](pool-allocs-memory-planning.md), [op-state-slots-design.md](op-state-slots-design.md)

---

## Table of Contents

- [Overview](#overview)
- [Current State](#current-state)
- [Architecture](#architecture)
  - [Storage Tiers](#storage-tiers)
  - [Capacity and Bandwidth Model](#capacity-and-bandwidth-model)
  - [Compile Time: Describe, Do Not Place](#compile-time-describe-do-not-place)
  - [Runtime: Residency Manager](#runtime-residency-manager)
  - [Placement Policy](#placement-policy)
  - [Dense Streaming](#dense-streaming)
  - [Access Patterns](#access-patterns)
  - [Expert Accessor](#expert-accessor)
- [Invariants](#invariants)
- [Rollout](#rollout)
- [Open Questions](#open-questions)
- [Related Documents](#related-documents)

---

## Overview

Two device classes run models whose weights exceed the memory the GPU can use:

- **Discrete GPU**: device memory is small (16 GB class) and host memory is
  large (64-128 GB). Weights that do not fit in device memory must live in host
  memory and cross PCIe, and only when host memory is also too small, on disk.
- **APU**: device and host memory are the same DRAM, but the memory the GPU can
  allocate is capped (dedicated carve-out plus the Windows shared GPU memory
  limit), and the machine may have less DRAM than the model.

All computation stays on the GPU. Weights outside device memory are moved to
the GPU when needed, by DMA copy or by kernels reading host memory directly.

Today where a weight lives is decided in three places that do not share
information: ORT partitioning, the `hip-externalize-constants` pass, and the
runtime. Each op that has to run with weights outside device memory adds a
special case at every one of those layers.

This document proposes one residency model for all weights: the compiler
describes each constant, the runtime places it against a single device-memory
budget, and ops read weights through `hipdnn_ep_constant_get` or an accessor
without knowing where they live.

---

## Current State

| Layer | What it decides | Information it lacks |
|-------|-----------------|----------------------|
| `hip-externalize-constants` ([constant-handling-design.md](constant-handling-design.md)) | GPU constants layout vs. disk-resident, by op type | Device memory size; the decision is stored in the EPContext |
| `inference_init` | Allocates the constants blob in one device allocation | Other sessions and partitions; later transient demand |
| Op runtime caches | Each cache (disk gather staging, zero-point unpack cache, dequantized weight cache, QMoE scratch, [transient arena](pool-allocs-memory-planning.md#session-transient-arena), pools) allocates on its own | A shared budget |

Consequences:

1. **The constants blob is all-or-nothing.** If it does not fit, session
   creation fails.
2. **Offload is per op.** Each op that may read weights outside device memory
   needs a compile-time eligibility rule, an entry in the
   `hip-resolve-extern-constants` allow list, a separate runtime wrapper, and a
   lowering branch:

   | Op | Runtime wrapper | Eligibility |
   |----|-----------------|-------------|
   | `hip.gather` | `wrap_gather_from_file` | Axis-0 data table ([disk-resident gather tables](constant-handling-design.md#disk-resident-gather-tables)) |
   | `hip.gather_block_quantized` | `wrap_gather_block_quantized_from_file` | Same |
   | `hip.qmoe` | `wrap_qmoe_offload` (proposed in [#1712](https://github.com/ROCm/hip-ep/pull/1712)) | No zero points; uniform expert layout |

   Dense weights (`hip.matmul_nbits`, attention, convolution) have no path. A
   dense model whose weights exceed device memory cannot run.
3. **Budgets are per `RuntimeState`.** Two partitions or sessions each size
   their caches from the free memory they observe, so the first one to run can
   take memory the second one needs.

Properties of the current runtime that this design relies on or must change:

- Generated code obtains every constant pointer through
  `hipdnn_ep_constant_get(state, index)` and never dereferences `RuntimeState`
  ([compiler-runtime-contract.md](compiler-runtime-contract.md)).
- All ops of a session run on one stream and no HIP graph capture is used, so a
  copy enqueued on the stream after a kernel cannot overwrite data that kernel
  reads.
- Outside `hip.loop` and `hip.if` bodies, the order in which dense weights are
  read is fixed at compile time.
- **Constant device pointers are assumed stable for the session.** Derived
  weight caches are keyed by the constant's device pointer: the fp16 scales in
  `MatmulNbitsState`, `ZpUnpackCache` used by `matmul_nbits` and `qmoe`, and on
  the CDNA (wave64) prefill path the dequantized fp16 weights. If a streaming
  buffer that held one constant is reused for another, such a cache returns the
  first constant's derived data. These caches also hold device memory outside
  any shared budget. On gfx11 they hold only zero points and scales and are
  small; the CDNA dequantized fp16 copy is up to four times the size of its
  int4 source.
- QMoE decode reads nothing back to the host. The slot cache of
  [#1712](https://github.com/ROCm/hip-ep/pull/1712) copies the routed expert ids
  back and synchronizes the stream on every call.

---

## Architecture

```
 Compile time                                 Runtime (per process)
 ┌──────────────────────────────┐            ┌────────────────────────────────────┐
 │ hip-externalize-constants    │  metadata  │ Residency manager                  │
 │  per constant: size, stage,  ├───────────▶│  budget shared by all RuntimeStates│
 │  access pattern, allowed     │            │  plan at inference_init            │
 │  tiers                       │            │  T0 device │ T1 pinned │ T2 file   │
 ├──────────────────────────────┤            └──────────┬─────────────────────────┘
 │ hip-schedule-constants       │                       │ pointer / accessor
 │  sink hip.get_constant into  │            ┌──────────▼─────────────────────────┐
 │  stage order                 │  call      │ hipdnn_ep_constant_get(state, i)   │
 └──────────────────────────────┘───────────▶│ row accessor │ expert accessor     │
                                             └────────────────────────────────────┘
```

### Storage Tiers

| Tier | Medium | How the GPU reads it |
|------|--------|----------------------|
| T0 | Device memory (`hipMalloc`). On an APU, the GPU-allocatable pool | Directly |
| T1 | Pinned host memory (`hipHostMalloc`, or `hipHostRegister` on a mapping) | DMA copy into a T0 buffer, or a kernel reads it in place (zero-copy) |
| T2 | The source weight file, memory-mapped | The host copies into pinned staging, then DMA into a T0 buffer |

T1 has two read modes:

- **Copy**: a copy engine moves data into a T0 streaming buffer on a copy
  stream, overlapping with compute. The data can be read many times once
  copied, so prefill and any reuse within a call read it at device-memory
  speed.
- **Zero-copy**: the kernel reads host memory over PCIe and needs no T0 buffer.
  Each read crosses PCIe, so it suits data read once per call, such as decode
  GEMV weights.

On a discrete GPU both modes are bounded by PCIe bandwidth. Which is faster for
decode GEMV is not measured.

T2 needs no separate RAM and disk tiers: when the file fits in free host memory
the OS page cache keeps it in RAM after the first read; otherwise reads go to
disk. The page cache is not counted against the GPU budget.

Device-class notes:

- **APU**: T0 and T1 are the same DRAM. On an iGPU, placing all constants in
  device memory gave 32% higher QPS than placing them in pinned host memory
  ([#111](https://github.com/ROCm/hip-ep/pull/111)), so T1 holds only what does
  not fit in T0. T1 adds capacity only if GPU-mapped pinned memory does not
  count against the shared GPU memory limit; otherwise an APU uses T0 and T2.
- **Discrete GPU**: if pinned memory counts against the shared GPU memory limit
  (by default about half of system memory), T1 is capped at that limit and the
  remainder falls to T2.

### Capacity and Bandwidth Model

Decode is bandwidth-bound. For one token:

```
t_token >= resident_bytes / BW_T0 + miss_bytes_T1 / BW_T1 + miss_bytes_T2 / BW_T2
```

where `resident_bytes` are weights read from T0 and `miss_bytes` are weights
that must cross into the GPU for this token. Copies on a separate stream can
hide part of the miss time behind compute on resident weights, but not more
than the compute time itself.

Bandwidths used below. Discrete GPU figures are nominal and must be measured
(see [Rollout](#rollout) step 4):

| Path | Bandwidth | Source |
|------|-----------|--------|
| APU GEMV from device memory | ~220 GB/s | Measured, int4 GEMV on gfx1151 |
| Discrete GPU device memory, 16 GB class | ~640 GB/s | Nominal |
| PCIe 4.0 / 5.0 x16, host to device | ~25 / ~50 GB/s | Nominal, after protocol overhead |
| NVMe Gen4 sequential read | ~7 GB/s | Nominal |

Weight sizes:

| Model | Total | Routed experts | Other weights | Expert bytes per token (decode) | Expert table per layer |
|-------|-------|----------------|---------------|---------------------------------|------------------------|
| Qwen3.6-35B-A3B int4, gs32 (40 layers, 256 experts, top-8) | 17.96 GiB | 16.88 GiB | 1.08 GiB | 0.53 GiB | 0.42 GiB |
| Qwen3.6-35B-A3B int2, gs32 | 10.06 GiB | 9.43 GiB | 0.63 GiB | 0.29 GiB | 0.24 GiB |
| Qwen3.8-Flash-Next int4, gs32 (48 layers, 512 experts, top-10) | 70.6 GB | ~68 GB (estimate) | ~2.7 GB (estimate) | ~1.3 GB (estimate) | ~1.4 GB (estimate) |

The Qwen3.6 rows sum the initializer sizes of the exported `text.onnx` by
consumer. The Flash-Next total is its constants blob size; the expert figures
are computed from the QMoE shapes (fc1 1280 x 2560, fc2 2560 x 640, fp16 group
scales) and ignore biases.

What follows:

- **Discrete GPU decode is bound by misses, not compute.** Qwen3.6 int4 reads
  ~1.6 GB per token; when every routed expert hits, that is ~2.6 ms at
  640 GB/s. On a 16 GB device not all experts fit, and if every routed expert
  misses, 0.53 GiB crosses PCIe 4.0 per token (~23 ms). The expert hit rate
  decides decode speed.
- **Prefill streams every expert table once per pass.** With chunked prefill,
  every chunk is a pass. Flash-Next moves ~68 GB per pass, ~2.7 s at
  25 GB/s. On a discrete GPU the prefill chunk should be as large as the
  transient budget allows.
- **A model larger than the shared limit does not fit in T1.** Flash-Next on a
  128 GB machine exceeds a ~64 GB shared limit, so part of the expert tables
  are served from T2, at host memcpy plus PCIe speed when cached and at NVMe
  speed when not.
- **APU reference point.** On an APU with about 8 GB of shared GPU memory,
  Qwen3.6-35B-A3B int2 with the expert slot cache of
  [#1712](https://github.com/ROCm/hip-ep/pull/1712) runs at 8.71 tokens/s with
  a 31.1 s TTFT on an English prompt.

### Compile Time: Describe, Do Not Place

`hip-externalize-constants` stops choosing disk residency by op type. For each
externalized constant it records in the model metadata
([compiler-runtime-contract.md](compiler-runtime-contract.md)):

- byte size;
- stage: the topological position of its first use;
- access pattern: `dense`, `row_gather` (axis-0 gather data),
  `expert_indexed` (leading dimension selected by routing), or `control_flow`
  (used inside a `hip.loop` or `hip.if` body);
- for `expert_indexed`, the op it belongs to (its expert group);
- allowed tiers, derived from the access pattern.

Rules:

- **Expert groups.** The operands of one MoE op that are indexed by expert id
  form one group. Weights and scales are slot-mapped and share the op's slot
  table: an expert is resident only when all of its slot-mapped operands are.
  Zero points and biases are small, stay in T0, and keep being indexed by the
  original expert id, so the reduce kernel's bias indexing and the zero-point
  unpack cache are unchanged.
- **Mixed use.** Allowed tiers are intersected over all uses of a constant, and
  over all slot-mapped operands of an expert group.
- **Control flow.** A `hip.loop` body reads its constants once per iteration
  and a `hip.if` body only on one branch, so their read order and count are not
  fixed at compile time. `control_flow` constants are placed in T0 and never
  streamed or offloaded.

The EPContext stores this metadata and no placement decision, so one EPContext
yields different placements on machines with different device memory. EPContext
import today copies the whole constants file to the GPU in one transfer; it
places entries one by one by their recorded offsets instead, like the streaming
path.

A new pass, `hip-schedule-constants`, runs after
`hip-resolve-extern-constants` and sinks each `hip.get_constant` to
immediately before its first use, so that outside control-flow bodies dense
constants are requested in stage order. `hip.get_constant` declares a memory
effect on a residency resource, so later CSE, canonicalization, or hoisting
cannot merge two requests for the same index (for example the gather and the
lm_head use of a tied embedding) or move a request across another one.

**Streaming windows.** The flat ONNX graph has no layer boundary the compiler
can rely on. Dense streaming therefore works on windows: runs of consecutive
stages that the runtime cuts by bytes to fit its streaming buffers. Expert
streaming works per MoE op, which is one model layer's experts.

### Runtime: Residency Manager

**Process-wide budget.** All `RuntimeState`s reserve device memory from one
ledger ([#1871](https://github.com/ROCm/hip-ep/pull/1871)). Every device buffer
a session owns reserves through it: the constants blob, streaming buffers,
expert slot pools, the transient arena, pools, op scratch, and derived weight
caches. Device memory that ORT allocates through the EP's device allocator,
such as the KV cache, is charged to the same ledger
([#2263](https://github.com/ROCm/hip-ep/pull/2263)).

**Budget definition.**

- The budget is a provider option. Without one the ledger only accounts and
  never rejects, and a failed `hipMalloc` is the only limit; a default derived
  from `hipMemGetInfo` waits for the margin measured in
  [Rollout](#rollout) step 4. On an APU, free memory covers the
  GPU-allocatable pool (dedicated plus shared).
- The ledger sees only this process. Memory that other processes (the desktop
  compositor, a browser) take after that point is not visible; whether WDDM
  then fails an allocation or pages device memory is measured in
  [Rollout](#rollout) step 4.
- Pinned host memory is tracked as a second budget, capped by the shared GPU
  memory limit if pinned memory counts against it.
- The T2 page cache is not budgeted.

**Planning at `inference_init`.** Inputs:

- the budget and the reservations of other sessions;
- an upper bound on transient memory: arena, pools, and op scratch at a maximum
  sequence length and prefill chunk size, from a provider option;
- a KV cache estimate passed as a provider option. The host application
  allocates the KV cache; if it allocates through the EP's device allocator,
  the ledger records the actual size and the option is only the planning
  estimate;
- per-constant metadata.

**Shrinking only between calls.** At the start of a call the host estimates
its transient demand from the input shapes. If that exceeds the bound, the
manager shrinks expert slot pools and streaming buffers before the call: it
synchronizes the stream, invalidates the affected slot table entries, and
releases the memory. Pools never shrink during a call, so a call always sees
the streaming buffers its plan was checked against.

**Reclaim on allocation failure.** The estimate can be low. When a charge or
an allocation still fails, the allocator synchronizes the stream, frees the
largest expert slot pool that no in-flight MoE op reads, and retries. The freed
pool is rebuilt at the next op that uses it, smaller by the bytes the failed
request took, halving down to one slot per expert; when even that does not fit,
its MoE ops share another pool. Its experts are read again from T1 or T2, so
outputs do not change. Only when every MoE op shares one minimal pool does the
allocation fail, and the graph returns an allocation error.

**`hipdnn_ep_constant_get` as the single entry point.**

- T0 constant: returns the device pointer.
- Streamed constant: returns the T0 streaming buffer that holds it, waiting on
  the copy event if the copy is in flight, or issuing the copy on a miss. The
  first request of a window also issues the copy of the next window on the
  copy stream, so prefetch needs no compiler hint.
- Zero-copy constant: returns the device-visible address of the pinned host
  memory.

**Observability.** `inference_init` logs the plan: bytes per tier, the budgets,
and the expected bytes moved per token
([#1834](https://github.com/ROCm/hip-ep/pull/1834) logs the device-memory
baseline). A provider option overrides the budget or forces every constant into
T0.

### Placement Policy

Placement is by access pattern and stage, not by a per-constant score; for
dense weights every constant is read once per token, so a bytes-per-token ratio
does not distinguish them, and expert routing frequency is unknown at compile
time.

T0 is filled in this order:

1. Transient bound, KV cache estimate, derived weight caches, `control_flow`
   constants, and the zero points and biases of expert groups.
2. Small `dense` constants read every token: norms, attention, routers, shared
   experts, convolution states.
3. Remaining `dense` constants in stage order. Constants that do not fit are
   streamed by window ([Dense Streaming](#dense-streaming)) and the double
   buffer is reserved here.
4. For each MoE op, `min(E, k x S)` expert slots, where `E` is the number of
   experts and `S` the maximum number of tokens in one decode step (batch size
   times one plus the speculative or multi-token-prediction tokens).
5. Remaining budget: more expert slots, spread evenly across MoE ops or by a
   routing-frequency profile.

Constants not in T0 go to T1 up to the pinned budget, then to T2. `row_gather`
tables are placed last and default to T2, since each call reads only a few
rows. When everything fits, every constant is in T0 and the runtime behaves as
it does today.

### Dense Streaming

Dense weights that overflow T0 stream by window through two window-sized T0
buffers from T1: while window `w` computes from one buffer, the copy stream
fills the other with window `w + 1`. Before the copy into a buffer starts, the
copy stream waits on an event recorded after the last kernel that reads the
buffer's previous window. Prefill reads each streamed window once per pass at
device-memory speed after the copy. Decode pays the full PCIe transfer of every
streamed window per token; zero-copy GEMV from T1 is the alternative for decode
and is chosen by measurement.

### Access Patterns

Most ops receive a plain pointer and are unchanged. Two patterns need an
accessor instead of a pointer, replacing the per-op wrappers listed in
[Current State](#current-state):

| Pattern | Accessor | Replaces |
|---------|----------|----------|
| `row_gather` | Row accessor: in T0, a device gather; in T1 or T2, copies the requested rows into a staging buffer | `wrap_gather_from_file`, `wrap_gather_block_quantized_from_file` |
| `expert_indexed` | Expert accessor: maps routed expert ids to slot rows of a slot pool | `wrap_qmoe_offload` |

A row accessor on a T0 table does not read indices back to the host. A new op
that consumes weights through a plain pointer needs no residency code.

### Expert Accessor

Decode reads `k` experts per MoE op per token; prefill of a long prompt reads
nearly all of them. Experts not in a slot are read from T1 when the pinned
budget holds them, else from T2. The slot cache of
[#1712](https://github.com/ROCm/hip-ep/pull/1712) is the first implementation;
it reads misses from the mapped file and synchronizes on every call, and moves
to the device-side fill below.

**Decode.**

1. The expert-to-slot table lives in device memory. A kernel rewrites routed
   expert ids to slot rows.
2. **T1 misses are filled on the device.** A fill kernel, launched on every
   call, assigns slots to missing experts from the op's slot range (replacement
   state also lives in device memory) and copies their slot-mapped operands
   from pinned host memory into those slots by reading T1 directly. With no
   misses it exits immediately. The host does not read anything back and the
   stream is not synchronized, whether experts hit or miss.
3. **T2 misses need the host.** When an op has experts backed by T2, the kernel
   writes the missing ids to pinned host memory and the host waits on an event,
   copies those experts through pinned staging into slots, and continues. Such
   ops pay one synchronization per token; the plan logs which ops are
   T2-backed.
4. Each MoE op owns a fixed slot range so that one op's misses do not evict
   another op's experts. Experts can be pinned in their slots at
   `inference_init` from a routing-frequency profile.
5. A slot is reused only after the kernels that read its previous expert have
   completed. Fills on the compute stream get this from stream order; a copy
   on another stream waits on an event recorded after those kernels.

**Cross-layer prefetch (optional).** Applying layer `L + 1`'s router weights
to the hidden states that feed layer `L`'s router predicts layer `L + 1`'s
routing, because residual layers change hidden states little between adjacent
layers ([Eliseev and Mazur, 2023](https://arxiv.org/abs/2312.17238), Section
3.2). Decode uses the prediction to start loading layer `L + 1`'s experts
before its router runs. A wrong prediction costs one wasted copy; routing and
outputs are unchanged.

1. The compiler pairs each `hip.qmoe` with the next layer's router weight
   constant and emits a prediction (GEMV and top-`k`) next to layer `L`'s
   router. A layer without a pairing gets no prediction.
2. The prediction kernel checks predicted ids against layer `L + 1`'s
   expert-to-slot table and fills the non-resident T1-backed ones on the
   device, as in a decode miss. Prediction never involves the host; predicted
   experts backed by T2 are not prefetched.
3. Prefetched experts land in a staging pool shared by all layers and do not
   evict resident experts. A staged expert moves into layer `L + 1`'s slot
   range only when layer `L + 1` routes to it. A staging entry is reused only
   after the kernels that read it have completed.

**Prefill.** The host knows the number of prompt tokens `T` of a call without
reading anything back, and chooses per MoE op from the expected number of
experts touched, `E x (1 - (1 - k / E)^T)`:

- Expected count fits the op's slot range (short prompt): the decode path.
- Most experts touched: whole-table streaming through two table-sized buffers,
  loading op `L + 1` while op `L` computes. Experts already resident in slots
  are not copied again; the fill kernel copies only the non-resident ones and
  the mapping sends each expert id either to its slot row or to its row in the
  streaming buffer. When two tables do not fit in the budget, the chunk is
  split into sub-chunks whose expected count fits the slot range, and each
  takes the decode path.

**Accumulation order.** The prefill reduction orders contributions by routed
expert id. When ids are rewritten to slot rows, the reduction receives the
original ids as its ordering key so the fp16 result does not change. Decode
accumulates in top-`k` slot order and is unaffected.

---

## Invariants

- Every constant pointer used by generated code comes from
  `hipdnn_ep_constant_get` or an accessor; generated code does not cache a
  pointer across a `hip.get_constant` boundary inserted by
  `hip-schedule-constants`.
- `hip.get_constant` is never merged or reordered with another
  `hip.get_constant`; its declared memory effect guarantees this, not the pass
  order.
- Derived weight caches are keyed by constant index, or invalidated when the
  constant's residency changes, and reserve their memory through the process
  budget.
- All slot-mapped operands of an expert group share one slot table; zero points
  and biases stay in T0 and are indexed by the original expert id.
- Constants used inside `hip.loop` or `hip.if` bodies stay in T0.
- All constants used by one op fit in the streaming buffers at the same time;
  the plan is rejected otherwise.
- Read after write: a copy into a T0 buffer is enqueued on the session stream,
  or on a copy stream the session stream waits on, before the kernels that read
  it.
- Write after read: a copy into a streaming buffer, staging entry, or expert
  slot starts only after the kernels that read its previous occupant have
  completed, either by stream order or by waiting on an event recorded after
  the last of them.
- Streaming buffers change size only between calls. A slot pool changes size
  only while no in-flight op reads it: reclaim frees it after synchronizing the
  stream, and the next op that uses it rebuilds it.
- HIP graph capture of `inference_compute` is incompatible with streamed
  constants, because their pointers change between calls.
- When the plan places every constant in T0, `hipdnn_ep_constant_get` is an
  array lookup, as it is today.

---

## Rollout

Each step can merge on its own.

| Step | Change | Effect |
|------|--------|--------|
| 1 | Log device memory use at `inference_init` ([#1834](https://github.com/ROCm/hip-ep/pull/1834)) | Baseline for later steps |
| 2 | Process-wide budget; existing caches and expert slot pools reserve through it, and a failed charge or allocation reclaims expert slots ([#1871](https://github.com/ROCm/hip-ep/pull/1871)); the EP device allocator charges the same budget and reclaims too ([#2263](https://github.com/ROCm/hip-ep/pull/2263)) | Sessions and partitions stop over-committing each other; an offloaded MoE model slows down instead of failing when transient memory grows |
| 3 | Per-constant metadata in the model metadata, no behavior change ([#1914](https://github.com/ROCm/hip-ep/pull/1914)) | EPContext no longer fixes placement |
| 4 | Microbenchmarks on a discrete GPU and an APU: host-to-device copy, zero-copy GEMV, and device-side fill bandwidth from pinned memory; whether pinned memory counts against the shared limit; WDDM behavior when device memory is over-committed; the cost of one stream synchronization per MoE op | Decides the T1 read mode, the pinned budget, and the margin |
| 5 | Derived weight caches keyed by constant index ([#1947](https://github.com/ROCm/hip-ep/pull/1947)) | Constant pointers may change without stale cache hits |
| 6 | Residency manager behind `hipdnn_ep_constant_get`, T1 tier, expert accessor with device-side fill (absorbs #1712; zero points and biases stay in T0, so zero-point QMoE is covered) | MoE models larger than device memory run with experts in host memory |
| 7 | Row accessor replaces the two disk gather wrappers | No per-op gather offload code |
| 8 | Dense window streaming and `hip-schedule-constants` | Dense models larger than device memory run |

---

## Open Questions

- Does GPU-mapped pinned host memory count against the Windows shared GPU
  memory limit? This sets the T1 capacity on a discrete GPU and decides whether
  T1 is useful on an APU.
- On a discrete GPU, is DMA copy or zero-copy faster for decode GEMV from T1?
- How should the host application pass the KV cache size, maximum sequence
  length, and prefill chunk size: a provider option, or values derived from the
  model metadata? Does OGA allocate the KV cache through the EP's device
  allocator, and does it allocate it for the full maximum length up front?
- Expert replacement policy inside a slot range, kept in device memory and
  updated by the fill kernel.
- Cross-layer prefetch is decided at implementation time, from measurements:
  - Prediction recall on the target models. The cited paper measures only
    Mixtral-8x7B (8 experts, top-2); models with many experts and larger `k`
    are unmeasured. Recall can be computed offline from recorded routing.
  - Whether it pays off per tier: a miss from T2 costs far more than one from
    T1.
  - Experts prefetched per layer and the staging pool size.
  - The cost of the prediction GEMV and the fill traffic of wrong predictions
    against the decode-miss time it hides.

---

## Related Documents

- [constant-handling-design.md](constant-handling-design.md) - Constant externalization, storage modes, and disk-resident gather tables that this design generalizes
- [compiler-runtime-contract.md](compiler-runtime-contract.md) - Model metadata fields the per-constant metadata extends; `hipdnn_ep_constant_get`
- [pool-allocs-memory-planning.md](pool-allocs-memory-planning.md) - Pools and the session transient arena that reserve from the process-wide budget
- [op-state-slots-design.md](op-state-slots-design.md) - Op-state slots that own the derived weight caches
