<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Weight Residency Design

**Date:** 2026-12-24
**Document Type:** Architecture
**Status:** Draft
**Related:** [constant-handling-design.md](constant-handling-design.md), [compiler-runtime-contract.md](compiler-runtime-contract.md), [pool-allocs-memory-planning.md](pool-allocs-memory-planning.md), [op-state-slots-design.md](op-state-slots-design.md)

---

## Table of Contents

- [Overview](#overview)
- [Scope](#scope)
- [Current State](#current-state)
- [Architecture](#architecture)
  - [Storage Tiers](#storage-tiers)
  - [Capacity Model](#capacity-model)
  - [Compile Time: Describe, Do Not Place](#compile-time-describe-do-not-place)
  - [Device Memory Budget](#device-memory-budget)
  - [Reclaim](#reclaim)
  - [Integrated GPU Shared Segment](#integrated-gpu-shared-segment)
  - [Residency Manager](#residency-manager)
  - [Expert Accessor](#expert-accessor)
  - [Row Accessor](#row-accessor)
  - [Dense Streaming](#dense-streaming)
- [Invariants](#invariants)
- [Rollout](#rollout)
- [Open Questions](#open-questions)
- [Related Documents](#related-documents)

---

## Overview

Two device classes run models whose weights exceed the memory the GPU can use:

- **Discrete GPU**: device memory is small (16-32 GB) and host memory is larger.
  Weights that do not fit live in host memory and cross PCIe, or on disk when
  host memory is also too small.
- **APU**: device and host memory are the same DRAM, but the memory the GPU can
  allocate is capped (dedicated carve-out plus the Windows shared GPU memory
  limit), and the machine may have less DRAM than the model.

All computation stays on the GPU. Weights outside device memory are moved to it
when needed.

This document defines one residency model for all weights: the compiler describes
each constant, the runtime places it against a device-memory budget, and ops
read weights through `hipdnn_ep_constant_get` or an accessor without knowing
where they live.

---

## Scope

The design supports:

| Case | Example | Rollout step |
|------|---------|--------------|
| MoE model whose expert tables exceed device memory | Qwen3.6-35B-A3B, Qwen3.8-Flash-Next | 6a, 6b (merged) |
| The same with quantized experts that have zero points | GLM-4.7-Flash, Step-3.5-Flash, GPT-OSS-120B | 6c |
| Transient or host-allocated memory that grows after the experts are placed | Long prompts, several sessions, speculative decoding | 2 |
| Integrated GPU whose shared memory segment fills up | 35B MoE models on a 32 GB machine | 2 |
| The same EPContext on machines with different device memory | - | 3, 6d |
| Dense model whose weights exceed device memory | DeepSeek-R1-Distill-Llama-70B int4 on a 32 GB device | 8 |

It does not cover:

- **Expert prefetch and faster misses.** Cross-layer prefetch
  ([#2349](https://github.com/ROCm/hip-ep/pull/2349)) and parallel file reads
  ([#2405](https://github.com/ROCm/hip-ep/pull/2405)) build on the slot cache
  and are designed there. They keep the [invariants](#invariants) below.
- **Eviction policy and routing-frequency profiles.** The slot cache calls a
  replacement policy; which one is not part of this design.
- **KV cache size.** Moving weights out of device memory does not help when the
  KV cache alone exceeds it.
- **`com.amd.QMoE`** (`hip.qmoe_amd`). Models use the `com.microsoft.QMoE`
  export instead.

---

## Current State

| Layer | What it decides | Information it lacks |
|-------|-----------------|----------------------|
| `hip-externalize-constants` ([constant-handling-design.md](constant-handling-design.md)) | GPU constants layout vs. disk-resident, by op type | Device memory size; the decision is stored in the EPContext |
| `inference_init` | Allocates the constants blob in one device allocation | Later transient demand |
| QMoE expert cache | At the first MoE call: all expert tables resident, or a slot cache sized from the memory then free | Memory that is allocated later |

What works:

- **Expert offload** ([#1712](https://github.com/ROCm/hip-ep/pull/1712)). Expert
  tables stay in the weight file. They become resident when they fit; otherwise
  a slot cache holds a subset, and pinned host copies serve misses for the MoE
  ops the host budget covers
  ([#2150](https://github.com/ROCm/hip-ep/pull/2150),
  [#2289](https://github.com/ROCm/hip-ep/pull/2289)).
- **Reclaim** ([#2314](https://github.com/ROCm/hip-ep/pull/2314)). When an
  allocation of a session fails, that session frees slot pools and retries.

What does not:

1. **The constants blob is all-or-nothing.** If it does not fit, session
   creation fails. Dense weights (`hip.matmul_nbits`, attention, convolution)
   have no other path.
2. **QMoE with zero points is not offloaded.** Its expert tables go into the
   constants blob.
3. **Reclaim does not reach every allocation.** It cannot free another session's
   slots, it does not run when ORT's allocator fails, and it never frees
   resident expert tables.
4. **The shared segment of an integrated GPU can overflow.** The driver then
   fails a later kernel instead of the allocation.
5. **Offload is per op.** `hip.gather`, `hip.gather_block_quantized`, and
   `hip.qmoe` each have their own eligibility rule, allow-list entry in
   `hip-resolve-extern-constants`, and lowering branch.
6. **A full constants file is copied to the GPU in one transfer**, so an
   EPContext that carries one cannot offload anything.

Properties of the current runtime that this design relies on or must change:

- Generated code obtains every constant pointer through
  `hipdnn_ep_constant_get(state, index)` and never dereferences `RuntimeState`
  ([compiler-runtime-contract.md](compiler-runtime-contract.md)).
- All kernels of a session run on one stream, and no HIP graph capture is used.
  The slot cache uploads on a second stream and orders the two with events.
- Outside `hip.loop` and `hip.if` bodies, the order in which dense weights are
  read is fixed at compile time.
- **Constant device pointers are assumed stable for the session.** Derived
  weight caches are keyed by the constant's device pointer: the fp16 scales in
  `MatmulNbitsState`, `ZpUnpackCache` used by `matmul_nbits` and `qmoe`, and on
  the CDNA (wave64) prefill path the dequantized fp16 weights. If a buffer that
  held one constant is reused for another, such a cache returns the first
  constant's derived data.

---

## Architecture

```
 Compile time                                 Runtime
 ┌──────────────────────────────┐            ┌────────────────────────────────────┐
 │ hip-externalize-constants    │  metadata  │ Residency manager                  │
 │  per constant: size, stage,  ├───────────▶│  budget of the model               │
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
| T1 | Pinned host memory | DMA copy into a T0 buffer, or a kernel reads it in place (zero-copy) |
| T2 | The source weight file | The host reads it into a pinned staging buffer, then DMA into a T0 buffer |

T1 has two read modes:

- **Copy** overlaps with compute on a copy stream. Data copied once can be read
  many times at device-memory speed.
- **Zero-copy** needs no T0 buffer, but every read crosses PCIe, so it suits
  data read once per call, such as decode GEMV weights.

T2 needs no separate RAM and disk tiers: the OS page cache keeps the file in RAM
when it fits in free host memory. The page cache is not counted against any
budget.

On an APU, T0 and T1 are the same DRAM, and pinned memory counts against the
shared GPU memory limit, so T1 adds no capacity there. It still saves the file
read on a miss, and gets only what T0 leaves
([Integrated GPU Shared Segment](#integrated-gpu-shared-segment)).

### Capacity Model

Decode is bandwidth-bound. For one token:

```
t_token >= resident_bytes / BW_T0 + miss_bytes_T1 / BW_T1 + miss_bytes_T2 / BW_T2
```

| Path | Bandwidth | Source |
|------|-----------|--------|
| APU GEMV from device memory | ~220 GB/s | Measured, int4 GEMV on gfx1151 |
| Discrete GPU device memory, 16 GB class | ~640 GB/s | Nominal |
| PCIe 4.0 / 5.0 x16, host to device | ~25 / ~50 GB/s | Nominal, after protocol overhead |
| NVMe Gen4 sequential read | ~7 GB/s | Nominal |

Weights of MoE models, summed from the initializers of the exported decoder:

| Model | Expert tables | Other weights | Zero points |
|-------|---------------|---------------|-------------|
| Qwen3.6-35B-A3B int4, gs32 (40 layers, 256 experts, top-8) | 18.1 GB | 1.2 GB | No |
| GLM-4.7-Flash int4, gs32 (46 MoE layers, 64 experts, top-4) | 16.1 GB | 1.9 GB | Yes |
| Step-3.5-Flash int2, gs64 (42 MoE layers, 288 experts, top-8) | 54.3 GB | 4.5 GB | Yes |
| GPT-OSS-120B int4, gs32 (36 layers, 128 experts, top-4) | 66.4 GB | 2.1 GB | Yes |

What follows:

- **Experts dominate.** With the expert tables offloaded, the remaining weights
  of each model fit a 16 GB device.
- **Discrete GPU decode is bound by misses, not compute.** Qwen3.6 int4 reads
  0.57 GB of experts per token. When all of them miss, that takes ~23 ms over
  PCIe 4.0. The hit rate, and so the number of slots, decides decode speed.
- **A long prefill chunk touches nearly every expert.** Each chunk is a pass
  over the expert tables, so the chunk should be as large as the transient
  budget allows.
- **A dense model pays for every streamed byte on every token.** Streaming makes
  such a model run; it does not make it fast.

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

- **Expert groups.** The weights, scales, zero points, and biases of one MoE op
  form one group. They share the op's slot table and tier, so one fill makes an
  expert complete and kernels index every operand by the same slot row.
- **Mixed use.** Allowed tiers are intersected over all uses of a constant, and
  over all operands of an expert group.
- **Control flow.** A `hip.loop` body reads its constants once per iteration
  and a `hip.if` body only on one branch, so their read order and count are not
  fixed at compile time. `control_flow` constants are placed in T0.

The EPContext stores this metadata and no placement decision, so one EPContext
yields different placements on machines with different device memory. Import
places the entries of the constants file one by one by their recorded offsets
instead of copying the file in one transfer.

### Device Memory Budget

The sessions of one model share one account
([#2067](https://github.com/ROCm/hip-ep/pull/2067)), which replaces the
process-wide ledger of [#2314](https://github.com/ROCm/hip-ep/pull/2314). The
account covers the constants, the KV cache and other host state, graph pools,
workspace, and expert slots. The host application sets the limit; without one,
the free device memory is the limit.

Experts are placed last, in what remains after:

1. constants that must be in T0;
2. state the host has allocated;
3. a forecast of the workspace and of graph pools that are acquired after the
   first MoE op.

When a required allocation does not fit even after [reclaim](#reclaim), the
graph returns an allocation error before any kernel uses the buffer.

### Reclaim

A forecast can be low, and other sessions allocate later. When an allocation
fails, the runtime synchronizes the streams that use a slot pool, frees the
pool, and retries. The next MoE op that needs the pool rebuilds it smaller, and
its experts are read again from T1 or T2, so outputs do not change.

Reclaim must work from every allocation path of the process:

| Allocation that fails | Memory it can take |
|-----------------------|--------------------|
| Session: pools, workspace, derived caches | Slot pools of this session |
| The same | Slot pools of other sessions on the device |
| ORT's device allocator: KV cache, graph inputs and outputs | Its own idle buffers of any size, then slot pools of any session |

The first row is merged. The other two are
[#2263](https://github.com/ROCm/hip-ep/pull/2263).

A MoE call in flight keeps its own pool. Resident expert tables become
reclaimable with the [residency manager](#residency-manager): their MoE ops
switch to the slot cache.

### Integrated GPU Shared Segment

On an integrated GPU under Windows, device allocations beyond the carve-out and
all pinned host memory share one segment, whose size is DXGI's
`SharedSystemMemory`. `hipMemGetInfo` counts the segment as free, and
allocations beyond its end succeed. A later kernel or copy then fails with
`hipErrorLaunchFailure`, so neither the budget nor reclaim sees the overflow.

The runtime measures what the segment can still take and uses it in two places
([#2426](https://github.com/ROCm/hip-ep/pull/2426)):

- a charge that would leave less than a margin is refused, which triggers
  reclaim;
- pinned expert copies are limited to the remainder, and checked again before
  each MoE op's copy is pinned.

Slots take priority over pinned copies: an expert runs only from a slot, and an
expert without a pinned copy can still be read from the file.

### Residency Manager

The manager plans at `inference_init` from the budget and the metadata, and
serves `hipdnn_ep_constant_get`.

T0 is filled in this order:

1. `control_flow` constants, and small `dense` constants read every token:
   norms, attention, routers, shared experts.
2. Remaining `dense` constants in stage order. The ones that do not fit are
   [streamed](#dense-streaming), and their buffers are reserved here.
3. Expert slots, at least one per expert for the smallest pool.

`row_gather` tables default to T2, since each call reads only a few rows. When
everything fits, every constant is in T0.

`hipdnn_ep_constant_get` returns:

- for a T0 constant, the device pointer;
- for a streamed constant, the T0 buffer that holds it, after waiting for or
  issuing its copy;
- for a zero-copy constant, the device-visible address of the pinned memory.

Two access patterns use an accessor instead of a plain pointer: the
[expert accessor](#expert-accessor) and the [row accessor](#row-accessor). An op
that consumes weights through a plain pointer needs no residency code.

`inference_init` logs the plan as bytes per tier
([#1834](https://github.com/ROCm/hip-ep/pull/1834) logs the device-memory
baseline). Until dense streaming exists, a plan that does not fit fails with the
number of bytes it needs.

### Expert Accessor

The slot cache is the expert accessor. Per MoE call it:

1. reads the routed expert ids back to the host;
2. assigns slots to experts that are not cached, evicting experts this call does
   not use;
3. copies the missing experts into their slots, from the pinned copy of the MoE
   op when it has one, else from the file through a pinned staging ring;
4. rewrites the ids to slot rows for the kernels.

A slot row holds every operand of the expert group. Zero points stay in the
packed layout of the file, in slots and in pinned copies. A kernel path that
needs unpacked zero points unpacks them per call into workspace, because a cache
keyed by the slot address would return the previous expert's data.

The prefill reduction orders contributions by the original expert id, not the
slot row, so fp16 results do not depend on slot assignment.

Whether the routing readback and its stream synchronization move to the device
is decided with the residency manager, from the measurement in
[Rollout](#rollout) step 4.

### Row Accessor

The row accessor replaces `wrap_gather_from_file` and
`wrap_gather_block_quantized_from_file`. For a table in T0 it gathers on the
device and reads no indices back. For a table in T1 or T2 it copies the
requested rows into a staging buffer.

### Dense Streaming

A new pass, `hip-schedule-constants`, runs after `hip-resolve-extern-constants`
and sinks each `hip.get_constant` to immediately before its first use, so that
dense constants are requested in stage order. `hip.get_constant` declares a
memory effect on a residency resource, so later passes cannot merge two requests
for the same index or move a request across another one.

The flat ONNX graph has no layer boundary the compiler can rely on. The runtime
therefore cuts the stages into windows by bytes and streams them through two
window-sized T0 buffers: while window `w` computes from one buffer, the copy
stream fills the other with window `w + 1`. Before a copy into a buffer starts,
the copy stream waits on an event recorded after the last kernel that reads the
buffer's previous window.

Prefill reads each streamed window once per pass. Decode transfers every
streamed window for every token; zero-copy GEMV from T1 is the alternative and
is chosen by measurement.

---

## Invariants

- Every constant pointer used by generated code comes from
  `hipdnn_ep_constant_get` or an accessor. Generated code does not cache a
  pointer across a `hip.get_constant` boundary inserted by
  `hip-schedule-constants`.
- `hip.get_constant` is never merged or reordered with another
  `hip.get_constant`.
- Derived weight caches are keyed by constant index, or invalidated when the
  constant's residency changes, and are charged to the budget.
- All operands of an expert group share one slot table and one tier.
- Constants used inside `hip.loop` or `hip.if` bodies stay in T0.
- All constants used by one op fit in the streaming buffers at the same time;
  the plan is rejected otherwise.
- Read after write: a kernel that reads a T0 buffer runs after the copy into it,
  by stream order or by waiting on the copy's event.
- Write after read: a copy into a streaming buffer or expert slot starts only
  after the kernels that read its previous content have completed.
- A slot pool is freed only while no MoE call uses it and after every stream
  that touches it is synchronized. Streaming buffers change size only between
  calls.
- Placement and reclaim do not change outputs.
- When every constant is in T0, `hipdnn_ep_constant_get` is an array lookup.

---

## Rollout

Each step merges on its own and leaves models that fit in device memory
unchanged.

| Step | Change | Depends on | Status |
|------|--------|------------|--------|
| 1 | Log device memory at `inference_init` | - | Merged, [#1834](https://github.com/ROCm/hip-ep/pull/1834) |
| 2a | Account device memory; reclaim the session's slot pools | - | Merged, [#2314](https://github.com/ROCm/hip-ep/pull/2314) |
| 2b | One account per model, workspace and pool forecast, allocation error instead of a null buffer | 2a | In review, [#2067](https://github.com/ROCm/hip-ep/pull/2067) |
| 2c | Shared-segment check on integrated GPUs | 2b | In review, [#2426](https://github.com/ROCm/hip-ep/pull/2426), to be reduced to this check |
| 2d | Reclaim across sessions and from ORT's allocator | 2b | In review, [#2263](https://github.com/ROCm/hip-ep/pull/2263), to be rebased on 2b |
| 3 | Per-constant metadata, no behavior change | 2b | In review, [#1914](https://github.com/ROCm/hip-ep/pull/1914) |
| 4 | Microbenchmarks: host-to-device copy, zero-copy GEMV, one stream synchronization per MoE op, pinned memory limit on a discrete GPU | - | Planned |
| 5 | Derived weight caches keyed by constant index | 3 | In review, [#1947](https://github.com/ROCm/hip-ep/pull/1947) |
| 6a | Expert slot cache | - | Merged, [#1712](https://github.com/ROCm/hip-ep/pull/1712) |
| 6b | Pinned host copies of expert tables | 6a | Merged, [#2150](https://github.com/ROCm/hip-ep/pull/2150), [#2289](https://github.com/ROCm/hip-ep/pull/2289) |
| 6c | Expert offload with zero points | 2b, 6b | Next |
| 6d | EPContext import places entries one by one | 3 | Planned |
| 6e | Residency manager; the slot cache becomes its expert accessor; resident tables become reclaimable | 2d, 5, 6d | Planned |
| 7 | Row accessor replaces the two disk gather wrappers | 6e | Planned |
| 8a | `hip-schedule-constants`, no behavior change | 6e | Planned |
| 8b | Dense window streaming | 4, 8a | Planned |

Acceptance:

| Step | Done when |
|------|-----------|
| 2c | 35B MoE models pass at 8K and 16K prompts on an integrated GPU whose shared segment they fill |
| 2d | A speculative-decoding run with a target and a drafter session completes on a 16 GB discrete GPU at the default budget |
| 3, 5, 8a | Outputs and memory use are unchanged |
| 6c | Greedy output is the same with offload off, resident tables, pinned copies, and file reads, for int4 and int2 experts |
| 6d | An EPContext with a full constants file runs a model whose expert tables exceed device memory |
| 6e | One plan places all constants, and a model with resident tables survives a later allocation that needs their memory |
| 7 | Disk gather models give the same output, and a table in T0 causes no readback |
| 8b | A dense model larger than device memory runs with the same greedy output as with all weights resident |

---

## Open Questions

- On a discrete GPU, does pinned host memory count against the Windows shared
  GPU memory limit? On an integrated GPU it does.
- On a discrete GPU, is DMA copy or zero-copy faster for decode GEMV from T1?
- Does removing the routing readback from the slot cache pay for a device-side
  slot table and fill kernel?
- How should slots and pinned copies split the shared segment of an integrated
  GPU? More slots favor decode, more pinned copies favor time to first token.
- Which dense model is the acceptance case of step 8b?

---

## Related Documents

- [constant-handling-design.md](constant-handling-design.md) - Constant externalization, storage modes, and disk-resident gather tables that this design generalizes
- [compiler-runtime-contract.md](compiler-runtime-contract.md) - Model metadata fields the per-constant metadata extends; `hipdnn_ep_constant_get`
- [pool-allocs-memory-planning.md](pool-allocs-memory-planning.md) - Pools, workspace, and the session transient arena
- [op-state-slots-design.md](op-state-slots-design.md) - Op-state slots that own the derived weight caches
