<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Weight Residency Design

**Date:** 2026-12-02
**Document Type:** Architecture
**Status:** Draft
**Related:** [constant-handling-design.md](constant-handling-design.md), [compiler-runtime-contract.md](compiler-runtime-contract.md), [pool-allocs-memory-planning.md](pool-allocs-memory-planning.md), [morphizen-ep-integration.md](morphizen-ep-integration.md)

---

## Table of Contents

- [Overview](#overview)
- [Current State](#current-state)
- [Architecture](#architecture)
  - [Storage Tiers](#storage-tiers)
  - [Compile Time: Describe, Do Not Place](#compile-time-describe-do-not-place)
  - [Runtime: Residency Manager](#runtime-residency-manager)
  - [Access Patterns](#access-patterns)
  - [Expert Accessor](#expert-accessor)
  - [Memory-Aware Partitioning](#memory-aware-partitioning)
- [Invariants](#invariants)
- [Rollout](#rollout)
- [Open Questions](#open-questions)
- [Related Documents](#related-documents)

---

## Overview

A session fails, or an op needs its own offload path, whenever the model's
weights do not fit in device memory. Where a weight lives is decided in three
places that do not share information: ORT partitioning, the
`hip-externalize-constants` pass, and the runtime. Each op that has to run with
weights outside device memory adds a special case at every one of those layers.

This document proposes one residency model for all weights: the compiler
describes each constant, the runtime places it against a single device-memory
budget, and ops read weights through `hipdnn_ep_constant_get` without knowing
where they live.

---

## Current State

| Layer | What it decides | Information it lacks |
|-------|-----------------|----------------------|
| `GetCapability` ([morphizen-ep-integration.md](morphizen-ep-integration.md)) | Claims every supported node | Device memory size |
| `hip-externalize-constants` ([constant-handling-design.md](constant-handling-design.md)) | GPU constants layout vs. disk-resident, by op type | Device memory size; the decision is stored in the EPContext |
| `inference_init` | Allocates the constants blob in one device allocation | Other sessions and partitions; later transient demand |
| Op runtime wrappers | Each cache (disk gather staging, zero-point unpack cache, QMoE scratch, [transient arena](pool-allocs-memory-planning.md#session-transient-arena), pools) allocates on its own | A shared budget |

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

Properties of the current runtime that this design relies on:

- Generated code obtains every constant pointer through
  `hipdnn_ep_constant_get(state, index)` and never dereferences `RuntimeState`
  ([compiler-runtime-contract.md](compiler-runtime-contract.md)).
- All ops of a session run on one stream, and no HIP graph capture is used, so
  a constant's device pointer may differ between calls, and a copy enqueued on
  the stream after a kernel cannot overwrite data that kernel reads.
- The order in which dense weights are read is fixed at compile time.

---

## Architecture

```
 Compile time                                 Runtime (per process)
 ┌──────────────────────────────┐            ┌────────────────────────────────────┐
 │ hip-externalize-constants    │  metadata  │ Residency manager                  │
 │  per constant: size, stage,  ├───────────▶│  budget shared by all RuntimeStates│
 │  access pattern, allowed     │            │  plan at inference_init            │
 │  tiers                       │            │  T0 device │ T1 host │ T2 file     │
 ├──────────────────────────────┤            └──────────┬─────────────────────────┘
 │ hip-schedule-constants       │                       │ pointer / accessor
 │  sink hip.get_constant,      │            ┌──────────▼─────────────────────────┐
 │  insert prefetch hints       │  call      │ hipdnn_ep_constant_get(state, i)   │
 └──────────────────────────────┘───────────▶│ row accessor │ expert accessor     │
                                             └────────────────────────────────────┘
 ORT partitioning
 ┌──────────────────────────────┐
 │ GetCapability with a weight  │  nodes past the budget go to the CPU EP (T3)
 │ byte budget (optional)       │
 └──────────────────────────────┘
```

### Storage Tiers

| Tier | Medium | Intended contents |
|------|--------|-------------------|
| T0 | Device memory (`hipMalloc`) | Weights read on every token: norms, attention, routers, shared experts, frequently routed experts |
| T1 | Pinned host memory read by kernels directly | Dense weights that do not fit in T0 on an APU; rarely used weights on a discrete GPU |
| T2 | Source file, memory-mapped, copied on demand into a T0 buffer | Expert tables, gather tables, layer-by-layer prefill streaming |
| T3 | Not claimed by the EP; runs on the ORT CPU EP | Layers beyond the device budget when T0–T2 cannot hold them |

T1 constraints:

- Placing all constants in pinned host memory on an iGPU lowered QPS by 32%
  relative to device memory ([#111](https://github.com/ROCm/hip-ep/pull/111)).
  T1 holds only what does not fit in T0.
- Whether GPU-mapped pinned host memory counts against the Windows shared GPU
  memory limit has not been measured. If it does, T1 does not extend the
  capacity available on an APU. This must be measured before T1 is
  implemented.

### Compile Time: Describe, Do Not Place

`hip-externalize-constants` stops choosing disk residency by op type. For each
externalized constant it records in the model metadata
([compiler-runtime-contract.md](compiler-runtime-contract.md)):

- byte size;
- stage: the topological position of its first use;
- access pattern: `dense`, `row_gather` (axis-0 gather data), or
  `expert_indexed` (leading dimension selected by routing);
- allowed tiers, derived from the access pattern.

The EPContext stores this metadata and no placement decision, so one EPContext
yields different placements on machines with different device memory.

A new pass, `hip-schedule-constants`, runs after
`hip-resolve-extern-constants`:

1. Sinks each `hip.get_constant` to immediately before its first use.
2. Inserts `hip.prefetch_constant(index)` a configurable number of ops before
   the use of each `dense` constant.

### Runtime: Residency Manager

**Process-wide budget.** All `RuntimeState`s reserve device memory from one
manager. Existing caches (disk gather staging, QMoE scratch, the transient
arena, expert slot pools) reserve through it instead of sizing themselves from
`hipMemGetInfo`.

**Planning at `inference_init`.** Inputs:

- device free memory and the reservations of other sessions;
- an upper bound on transient memory: pool sizes and op scratch for the maximum
  sequence length, from the compiler or a provider option;
- a KV cache estimate passed as a provider option (the host application
  allocates the KV cache outside the EP);
- per-constant metadata.

Constants are sorted by expected bytes read per token divided by size and
placed into T0 in that order. The remainder is placed by access pattern:
`expert_indexed` into an expert slot cache, `row_gather` into T2, `dense` into
T1 or a T2 streaming buffer. When everything fits, the plan places every
constant in T0 and the runtime behaves as it does today.

**`hipdnn_ep_constant_get` as the single entry point.**

- T0 constant: returns the device pointer.
- Streamed constant: ensures the constant is in a T0 streaming buffer, copying
  from T1 or T2 on the session stream on a miss, and returns that buffer's
  pointer. Eviction is safe because the copy is stream-ordered after every
  earlier kernel.
- `hip.prefetch_constant`: starts the same copy early, on a copy stream with an
  event the compute stream waits on.

**Observability.** `inference_init` logs the plan: bytes per tier, the budget,
and the expected bytes moved per token. A provider option overrides the budget
or forces every constant into T0.

### Access Patterns

Most ops receive a plain pointer and are unchanged. Two patterns need an
accessor instead of a pointer, replacing the per-op wrappers listed in
[Current State](#current-state):

| Pattern | Accessor | Replaces |
|---------|----------|----------|
| `row_gather` | Row accessor: copies the requested rows into a staging buffer | `wrap_gather_from_file`, `wrap_gather_block_quantized_from_file` |
| `expert_indexed` | Expert accessor: maps routed expert ids to slot rows of a slot pool | `wrap_qmoe_offload` |

A new op that consumes weights through a plain pointer needs no residency
code.

### Expert Accessor

Decode reads `k` experts per layer per token; prefill reads nearly all experts
of each layer. The accessor treats them separately.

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

### Memory-Aware Partitioning

`GetCapability` accepts an optional weight byte budget. It accumulates the
weight bytes of claimed nodes in topological order and stops claiming at the
first layer boundary past the budget; ORT assigns the remaining nodes to the
CPU EP. This makes a dense model that exceeds device memory runnable before
dense streaming exists. ORT CPU EP coverage and performance for the affected
ops (`MatMulNBits`, `GroupQueryAttention`, `QMoE`) must be checked per model.

---

## Invariants

- Every constant pointer used by generated code comes from
  `hipdnn_ep_constant_get` or an accessor; generated code does not cache a
  pointer across a `hip.get_constant` boundary inserted by
  `hip-schedule-constants`.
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
| 1 | Log device memory use at `inference_init` (constants, caches, arena, pools) | Baseline for later steps |
| 2 | Process-wide budget; existing caches reserve through it | Sessions and partitions stop over-committing each other |
| 3 | `GetCapability` weight byte budget | Dense models larger than device memory run, partly on CPU |
| 4 | Per-constant metadata in the model metadata, no behavior change | EPContext no longer fixes placement |
| 5 | Residency manager behind `hipdnn_ep_constant_get`; `hip-schedule-constants`; dense streaming | Dense models stream from T2 on the GPU |
| 6 | Row and expert accessors replace the per-op wrappers | No per-op offload code |
| 7 | T1 tier, if the shared-memory measurement allows it | Kernels read overflow weights from host memory without copies |

---

## Open Questions

- Does GPU-mapped pinned host memory count against the Windows shared GPU
  memory limit? This decides whether T1 is useful on an APU.
- How should the host application pass the KV cache size and maximum sequence
  length: a provider option, or a value derived from the model metadata?
- For decode of a dense model, weights outside T0 are read once per token. Is
  T1, T2 streaming, or T3 partitioning fastest for that case on each device
  class? This needs a benchmark before step 5.
- Cross-layer prefetch is decided at implementation time, from measurements:
  - Prediction recall on the target models. The cited paper measures only
    Mixtral-8x7B (8 experts, top-2); models with many experts and larger `k`
    are unmeasured. Recall can be computed offline from recorded routing.
  - Whether it pays off per tier: misses served from T2 are expensive, while
    experts already in T1 may be cheaper to read in place.
  - Experts prefetched per layer and the staging pool size.
  - Whether issuing a prefetch makes the host wait on layer `L`'s prediction,
    and whether that wait costs less than the miss it avoids.

---

## Related Documents

- [constant-handling-design.md](constant-handling-design.md) - Constant externalization, storage modes, and disk-resident gather tables that this design generalizes
- [compiler-runtime-contract.md](compiler-runtime-contract.md) - Model metadata fields the per-constant metadata extends; `hipdnn_ep_constant_get`
- [pool-allocs-memory-planning.md](pool-allocs-memory-planning.md) - Pools and the session transient arena that reserve from the process-wide budget
- [morphizen-ep-integration.md](morphizen-ep-integration.md) - `GetCapability` and provider options used by memory-aware partitioning
