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
  - [Dense Layer Streaming](#dense-layer-streaming)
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
- The order in which dense weights are read is fixed at compile time.
- **Constant device pointers are assumed stable for the session.** Derived
  weight caches are keyed by the constant's device pointer: the dequantized
  fp16 weights and fp16 scales in `MatmulNbitsState`, and `ZpUnpackCache` used
  by `matmul_nbits` and `qmoe`. If a streaming buffer that held one constant is
  reused for another, such a cache returns the first constant's derived data.
  These caches also hold device memory outside any shared budget; a
  dequantized fp16 copy is up to four times the size of its int4 source.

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
 │  sink hip.get_constant,      │            ┌──────────▼─────────────────────────┐
 │  insert prefetch hints       │  call      │ hipdnn_ep_constant_get(state, i)   │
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
- access pattern: `dense`, `row_gather` (axis-0 gather data), or
  `expert_indexed` (leading dimension selected by routing);
- allowed tiers, derived from the access pattern. A constant with uses of
  several patterns gets the intersection of their allowed tiers.

The EPContext stores this metadata and no placement decision, so one EPContext
yields different placements on machines with different device memory. EPContext
import today copies the whole constants file to the GPU in one transfer; it
places entries one by one by their recorded offsets instead, like the streaming
path.

A new pass, `hip-schedule-constants`, runs after
`hip-resolve-extern-constants`:

1. Sinks each `hip.get_constant` to immediately before its first use.
2. Inserts `hip.prefetch_constant(index)` before the layer that precedes the
   use of each streamed `dense` constant.

### Runtime: Residency Manager

**Process-wide budget.** All `RuntimeState`s reserve device memory from one
ledger ([#1871](https://github.com/ROCm/hip-ep/pull/1871)). Every device buffer
a session owns reserves through it: the constants blob, streaming buffers,
expert slot pools, the transient arena, pools, op scratch, and derived weight
caches.

**Budget definition.**

- Discrete GPU: device memory reported by HIP, minus a margin.
- APU: the GPU-allocatable pool (dedicated plus shared), minus a margin.
- Pinned host memory is tracked as a second budget, capped by the shared GPU
  memory limit if pinned memory counts against it.
- The T2 page cache is not budgeted.

**Planning at `inference_init`.** Inputs:

- the budget and the reservations of other sessions;
- an upper bound on transient memory: arena, pools, and op scratch at a maximum
  sequence length and prefill chunk size, from a provider option;
- a KV cache estimate passed as a provider option (the host application
  allocates the KV cache outside the EP);
- per-constant metadata.

When transient demand exceeds its bound at run time, the manager shrinks
expert slot pools and streaming buffers to make room before failing the call.

**`hipdnn_ep_constant_get` as the single entry point.**

- T0 constant: returns the device pointer.
- Streamed constant: returns the T0 streaming buffer that holds it, waiting on
  the copy event if the copy is in flight, or issuing the copy on a miss.
- Zero-copy constant: returns the device-visible address of the pinned host
  memory.
- `hip.prefetch_constant`: issues the copy early on the copy stream and records
  an event the compute stream waits on.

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

1. Transient bound, KV cache estimate, and derived weight caches.
2. Small `dense` constants read every token: norms, attention, routers, shared
   experts, convolution states.
3. Remaining `dense` constants, by whole layer in stage order. Layers that do
   not fit are streamed ([Dense Layer Streaming](#dense-layer-streaming)) and
   their double buffer is reserved here.
4. For each MoE layer, at least `k` expert slots.
5. Remaining budget: more expert slots, spread evenly across MoE layers or by a
   routing-frequency profile.

Constants not in T0 go to T1 up to the pinned budget, then to T2. `row_gather`
tables are placed last and default to T2, since each call reads only a few
rows. When everything fits, every constant is in T0 and the runtime behaves as
it does today.

### Dense Layer Streaming

Dense weights that overflow T0 stream by whole layer through two layer-sized T0
buffers from T1: while layer `L` computes from one buffer, the copy stream
fills the other with layer `L + 1`. Prefill reads each streamed layer once per
pass at device-memory speed after the copy. Decode pays the full PCIe transfer
of every streamed layer per token; zero-copy GEMV from T1 is the alternative
for decode and is chosen by measurement.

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

Decode reads `k` experts per layer per token; prefill reads nearly all experts
of each layer. The accessor treats them separately. Experts not in a slot are
read from T1 when the pinned budget holds them, else from T2. The slot cache of
[#1712](https://github.com/ROCm/hip-ep/pull/1712) is the first implementation;
it reads misses from the mapped file and moves to a T1 backing store here.

**Decode.**

1. The expert-to-slot table lives in device memory. A kernel rewrites routed
   expert ids to slot rows. When every expert hits, the host is not involved
   and the stream is not synchronized.
2. On a miss, the kernel writes the missing expert ids to pinned host memory.
   The host waits on an event, copies the missing experts into free slots, and
   the stream continues.
3. Each layer owns a fixed slot range so that one layer's misses do not evict
   another layer's experts. Experts can be pinned in their slots at
   `inference_init` from a routing-frequency profile.
4. A decode pool needs at least `k` slots per layer, not one slot per expert.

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
2. The prediction kernel checks predicted ids against the expert-to-slot
   table and writes only non-resident ones to the pinned miss buffer, next to
   layer `L`'s misses. The all-hit path stays host-free.
3. Prefetched experts land in a staging pool shared by all layers and do not
   evict resident experts. A staged expert moves into layer `L + 1`'s slot
   range only when layer `L + 1` routes to it.

**Prefill.** Prefill bypasses the decode slots and streams one layer's expert
tables at a time through two layer-sized buffers, loading layer `L + 1` while
layer `L` computes. When two layers do not fit in the budget, it falls back to
per-expert loading.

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
- Derived weight caches are keyed by constant index, or invalidated when the
  constant's residency changes, and reserve their memory through the process
  budget.
- All constants used by one op fit in the streaming buffers at the same time;
  the plan is rejected otherwise.
- Copies into a T0 buffer are enqueued on the session stream, or on a copy
  stream the session stream waits on, before the kernels that read them.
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
| 2 | Process-wide budget; existing caches reserve through it ([#1871](https://github.com/ROCm/hip-ep/pull/1871)) | Sessions and partitions stop over-committing each other |
| 3 | Per-constant metadata in the model metadata, no behavior change | EPContext no longer fixes placement |
| 4 | Microbenchmarks: host-to-device copy and zero-copy GEMV bandwidth, and whether pinned memory counts against the shared limit, on a discrete GPU and an APU | Decides the T1 read mode and the pinned budget |
| 5 | Residency manager behind `hipdnn_ep_constant_get`, T1 tier, expert accessor (absorbs #1712) | MoE models larger than device memory run with experts in host memory |
| 6 | Row accessor replaces the two disk gather wrappers | No per-op gather offload code |
| 7 | Derived weight caches keyed by constant index | Prerequisite for streaming dense weights |
| 8 | Dense layer streaming and `hip-schedule-constants` | Dense models larger than device memory run |

---

## Open Questions

- Does GPU-mapped pinned host memory count against the Windows shared GPU
  memory limit? This sets the T1 capacity on a discrete GPU and decides whether
  T1 is useful on an APU.
- On a discrete GPU, is DMA copy or zero-copy faster for decode GEMV from T1?
- How should the host application pass the KV cache size, maximum sequence
  length, and prefill chunk size: a provider option, or values derived from the
  model metadata?
- Cross-layer prefetch is decided at implementation time, from measurements:
  - Prediction recall on the target models. The cited paper measures only
    Mixtral-8x7B (8 experts, top-2); models with many experts and larger `k`
    are unmeasured. Recall can be computed offline from recorded routing.
  - Whether it pays off per tier: a miss from T2 costs far more than one from
    T1.
  - Experts prefetched per layer and the staging pool size.
  - Whether issuing a prefetch makes the host wait on layer `L`'s prediction,
    and whether that wait costs less than the miss it avoids.

---

## Related Documents

- [constant-handling-design.md](constant-handling-design.md) - Constant externalization, storage modes, and disk-resident gather tables that this design generalizes
- [compiler-runtime-contract.md](compiler-runtime-contract.md) - Model metadata fields the per-constant metadata extends; `hipdnn_ep_constant_get`
- [pool-allocs-memory-planning.md](pool-allocs-memory-planning.md) - Pools and the session transient arena that reserve from the process-wide budget
- [op-state-slots-design.md](op-state-slots-design.md) - Op-state slots that own the derived weight caches
