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
  - [Device Memory Budget](#device-memory-budget)
  - [Reclaim](#reclaim)
  - [Integrated GPU Shared Segment](#integrated-gpu-shared-segment)
  - [Expert Groups and Layouts](#expert-groups-and-layouts)
  - [Expert Placement](#expert-placement)
  - [Expert Slot Cache](#expert-slot-cache)
  - [EPContext](#epcontext)
- [Invariants](#invariants)
- [Rollout](#rollout)
- [Follow-up: Dense Weights](#follow-up-dense-weights)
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

In the MoE models this design targets, the expert tables are more than 85% of
the weights and a token reads only a few experts. The design therefore keeps all
other weights in device memory and serves the expert tables from a cache whose
size follows the memory that is left. All computation stays on the GPU.

Dense weights that exceed device memory need a different mechanism. It is
collected in [Follow-up: Dense Weights](#follow-up-dense-weights) and starts
after the work in this document is done; nothing before that section depends on
it.

---

## Scope

| Case | Example | Rollout step |
|------|---------|--------------|
| MoE model whose expert tables exceed device memory | Qwen3.6-35B-A3B, Qwen3.8-Flash-Next | 6a, 6b (merged) |
| The same with quantized experts that have zero points | GLM-4.7-Flash, Step-3.5-Flash, GPT-OSS-120B | 6c |
| Memory that grows after the experts are placed | Long prompts, several sessions, speculative decoding | 2b, 2d, 6d |
| Integrated GPU whose shared memory segment fills up | 35B MoE models on a 32 GB machine | 2c |
| MoE ops with different expert layouts in one model | Mixed-precision quantization | 6e |
| EPContext that carries its own constants file | - | 6g |

Not covered:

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

1. **Zero points disable offload.** The expert tables of such a QMoE go into the
   constants blob, and session creation fails when the blob does not fit.
2. **Resident tables can fail halfway.** The first MoE call decides that all
   tables fit, but each op allocates its table when it first runs. Memory taken
   in between makes a later op fail, and the session with it.
3. **One different layout disables offload for the whole model**, with only a
   debug message.
4. **Reclaim does not reach every allocation.** It cannot free another session's
   slots, it does not run when ORT's allocator fails, and it never frees
   resident tables.
5. **Reclaimed pools never grow back.** One long prompt slows the session down
   for the rest of its life.
6. **The shared segment of an integrated GPU can overflow.** The driver then
   fails a later kernel instead of the allocation.
7. **An EPContext with a full constants file cannot offload.** The compiler
   disables offload for it, and import copies the file to the GPU in one
   transfer.

---

## Architecture

### Storage Tiers

| Tier | Medium | Holds |
|------|--------|-------|
| T0 | Device memory. On an APU, the GPU-allocatable pool | All non-expert weights; expert slots or resident expert tables |
| T1 | Pinned host memory | Copies of the expert tables, up to the host budget |
| T2 | The weight file, through the OS page cache | Everything |

A missing expert is copied from T1 when its MoE op has a pinned copy, else read
from T2 into a pinned staging ring and copied from there. The page cache is not
counted against any budget.

On an APU, T0 and T1 are the same DRAM, and pinned memory counts against the
shared GPU memory limit. T1 still saves the file read on a miss, but gets only
what T0 leaves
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

Weights, summed from the initializers of the exported decoder:

| Model | Expert tables | Other weights | Zero points |
|-------|---------------|---------------|-------------|
| Qwen3.6-35B-A3B int4, gs32 (40 layers, 256 experts, top-8) | 18.1 GB | 1.2 GB | No |
| GLM-4.7-Flash int4, gs32 (46 MoE layers, 64 experts, top-4) | 16.1 GB | 1.9 GB | Yes |
| Step-3.5-Flash int2, gs64 (42 MoE layers, 288 experts, top-8) | 54.3 GB | 4.5 GB | Yes |
| GPT-OSS-120B int4, gs32 (36 layers, 128 experts, top-4) | 66.4 GB | 2.1 GB | Yes |

What follows:

- **Discrete GPU decode is bound by misses, not compute.** Qwen3.6 int4 reads
  0.57 GB of experts per token. When all of them miss, that takes ~23 ms over
  PCIe 4.0. The hit rate, and so the number of slots, decides decode speed, so
  slots get all memory that nothing else needs.
- **A long prefill chunk touches nearly every expert.** Each chunk is a pass
  over the expert tables, so the chunk should be as large as the transient
  budget allows.

### Device Memory Budget

The sessions of one model share one account
([#2067](https://github.com/ROCm/hip-ep/pull/2067)), which replaces the
process-wide ledger of [#2314](https://github.com/ROCm/hip-ep/pull/2314). The
account covers the constants, the KV cache and other host state, graph pools,
workspace, and experts. The host application sets the limit; without one, the
free device memory is the limit.

When a required allocation does not fit even after [reclaim](#reclaim), the
graph returns an allocation error before any kernel uses the buffer.

### Reclaim

A forecast can be low, and other sessions allocate later. When an allocation
fails, the runtime synchronizes the streams that use a slot pool, frees the
pool, and retries. The next MoE op that needs the pool rebuilds it smaller, and
its experts are read again from T1 or T2, so outputs do not change.

**Where it runs.** Every allocation path of the process can trigger it:

| Allocation that fails | Memory it can take |
|-----------------------|--------------------|
| Session: pools, workspace, derived caches | Expert memory of this session |
| The same | Expert memory of other sessions on the device |
| ORT's device allocator: KV cache, graph inputs and outputs | Its own idle buffers of any size, then expert memory of any session |

A MoE call in flight keeps its own pool.

**Resident tables are reclaimable.** Reclaim frees the resident tables that no
call in flight reads, and the cache continues as a slot cache.

**Growing back.** At the start of a call, a pool that was reclaimed is rebuilt
larger when the free memory again covers what it lost plus the reserve. A pool
that was reclaimed recently is left alone, so that alternating long and short
prompts do not rebuild it on every call.

**Reclaim needs a failure to react to.** `hipMalloc` can succeed beyond what the
device backs. On an integrated GPU the
[shared-segment check](#integrated-gpu-shared-segment) turns the overflow into a
refused charge. Whether Windows behaves the same way on a discrete GPU is
measured in [Rollout](#rollout) step 4; if it does, the same refusal is needed
there, based on the device's own memory.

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

### Expert Groups and Layouts

**Expert group.** The weights, scales, zero points, and biases of one MoE op
form one group. They share the op's slot table and tier, so one fill makes an
expert complete and kernels index every operand by the same slot row.

**Layout class.** MoE ops whose expert operands have the same shapes and element
types form a layout class. A slot pool serves ops of one class only, because
kernels address a row by the operand's own stride. Each class gets at least one
pool with one slot per expert; the remaining slots are divided by the bytes the
classes read per token.

**Ineligible ops.** An op whose expert operands are not constants from a file
keeps its tables in the constants blob. This does not affect the other ops, and
the compiler reports it as a warning with the size of the tables.

### Expert Placement

Experts are placed at the first MoE call, not at session creation, because the
host allocates the KV cache in between. They get what remains after:

1. the constants blob;
2. state the host has allocated;
3. a forecast of the workspace and of graph pools that are acquired after the
   first MoE op;
4. a reserve.

If all tables fit, they are resident, and every table is allocated in that call
before the first one is used. If one of these allocations fails, the call frees
them and continues with the slot cache. Otherwise the slot cache takes the
memory.

### Expert Slot Cache

Per MoE call the slot cache:

1. reads the routed expert ids back to the host;
2. assigns slots to experts that are not cached, evicting experts this call does
   not use;
3. copies the missing experts into their slots from T1 or T2;
4. rewrites the ids to slot rows for the kernels.

Zero points stay in the packed layout of the file, in slots and in pinned
copies. A kernel path that needs unpacked zero points unpacks them per call into
workspace, because a cache keyed by the slot address would return the previous
expert's data.

The prefill reduction orders contributions by the original expert id, not the
slot row, so fp16 results do not depend on slot assignment.

### EPContext

An EPContext either refers to the original weight file or carries a full
constants file. Offload works with the first today. For the second:

- **Compile time.** The compiler marks expert tables as disk-resident in a full
  constants file too, with their offset in that file.
- **Import.** Entries are placed one by one by their recorded offsets, and
  expert tables are skipped.
- **Reading experts.** The slot cache opens the weight file by path and reads at
  an offset. A constants file is reached through `morphizen::FileSystem`, whose
  reader has only sequential reads and an optional mapping. It gains a
  positioned read, and the slot cache reads both kinds of file through one
  interface.

The offsets, sizes, and the disk-resident flag are already in the model
metadata, so this needs no new fields.

---

## Invariants

- All operands of an expert group share one slot table and one tier.
- A slot pool serves one layout class.
- Read after write: a kernel that reads a slot runs after the copy into it, by
  stream order or by waiting on the copy's event.
- Write after read: a copy into a slot starts only after the kernels that read
  its previous expert have completed.
- Expert memory is freed only while no MoE call uses it and after every stream
  that touches it is synchronized.
- No kernel runs on a buffer whose allocation failed.
- Derived data of an expert is never cached by slot address.
- Placement and reclaim do not change outputs.
- A model that fits in device memory does no readback and no copy per call.

---

## Rollout

Each step merges on its own.

| Step | Change | Depends on | Status |
|------|--------|------------|--------|
| 1 | Log device memory at `inference_init` | - | Merged, [#1834](https://github.com/ROCm/hip-ep/pull/1834) |
| 2a | Account device memory; reclaim the session's slot pools | - | Merged, [#2314](https://github.com/ROCm/hip-ep/pull/2314) |
| 6a | Expert slot cache | - | Merged, [#1712](https://github.com/ROCm/hip-ep/pull/1712) |
| 6b | Pinned host copies of expert tables | 6a | Merged, [#2150](https://github.com/ROCm/hip-ep/pull/2150), [#2289](https://github.com/ROCm/hip-ep/pull/2289) |
| 2b | One account per model, workspace and pool forecast, allocation error instead of a null buffer | 2a | In review, [#2067](https://github.com/ROCm/hip-ep/pull/2067) |
| 2c | Shared-segment check on integrated GPUs | 2b | In review, [#2426](https://github.com/ROCm/hip-ep/pull/2426), to be reduced to this check |
| 6c | Expert offload with zero points | 2b | Next |
| 2d | Reclaim across sessions and from ORT's allocator | 2b | In review, [#2263](https://github.com/ROCm/hip-ep/pull/2263), to be rebased on 2b |
| 6d | Allocate resident tables together, fall back to the slot cache, make them reclaimable | 2b | Planned |
| 6e | Layout classes; warning for ineligible ops | 6c | Planned |
| 6f | Reclaimed pools grow back | 2d | Planned |
| 6g | Expert offload from a full constants file | 6c | Planned |
| 4 | Measure: `hipMalloc` beyond device memory on a discrete GPU under Windows, pinned memory limit there, cost of the routing readback | - | Planned |

Acceptance:

| Step | Done when |
|------|-----------|
| 2c | 35B MoE models pass at 8K and 16K prompts on an integrated GPU whose shared segment they fill |
| 6c | Greedy output is the same with offload off, resident tables, pinned copies, and file reads, for int4 and int2 experts |
| 2d | A speculative-decoding run with a target and a drafter session completes on a 16 GB discrete GPU at the default budget |
| 6d | A model whose tables fit at the first call survives a later allocation that needs their memory, with the same greedy output |
| 6e | A model with two expert layouts runs with both offloaded |
| 6f | Decode speed after a long prompt returns to its value before it |
| 6g | An EPContext with a full constants file runs a model whose expert tables exceed device memory |

---

## Follow-up: Dense Weights

This work starts after the rollout above. It refactors how all constants are
placed so that a model whose dense weights exceed device memory can run. Until
then such a model fails at session creation with the size it needs.

**What to expect.** Decode reads every dense weight for every token, so each
byte outside device memory crosses PCIe once per token.
DeepSeek-R1-Distill-Llama-70B int4 (38.0 GB) on a 32 GB device at an 8K context
leaves about 9.4 GB to stream, which bounds decode at 2.7 tokens/s over PCIe 4.0
and 5.3 over PCIe 5.0. The first step is to confirm this bound with a benchmark
and decide whether the use case justifies the rest.

### Design

**Metadata.** `hip-externalize-constants` records for each constant its stage
(position of the op that reads it), access pattern (`dense`, `row_gather`,
`expert_indexed`, `control_flow`), and allowed tiers.

**Which constants can stream.** Only `dense` constants with exactly one use
outside `hip.loop` and `hip.if` bodies. Generated code requests a constant once
and shares the pointer between its uses, so a second use would read a buffer
that already holds another window.

**Residency manager.** `hipdnn_ep_constant_get` is backed by a manager that
places the constants. It needs the KV cache and transient bounds before it
uploads dense weights at session creation, so dense streaming requires a model
budget with a context length. Experts keep their placement at the first MoE
call. The slot cache becomes the manager's expert accessor, and a row accessor
replaces `wrap_gather_from_file` and `wrap_gather_block_quantized_from_file`.

**Streaming.** A new pass, `hip-schedule-constants`, sinks each
`hip.get_constant` to immediately before its use. The runtime cuts the stages
into windows by bytes and streams them through two window-sized buffers: while
window `w` computes, the copy stream fills the other buffer with the next
streamed window. Streamed windows are spread between resident ones, so that
copies overlap with compute on resident weights.

**Failure.** `hipdnn_ep_constant_get` returns a pointer that generated code does
not check today. Once it can fail, the graph must return an error before a
kernel uses the pointer.

**Derived caches.** Caches keyed by a constant's device pointer return stale
data when a buffer is reused. They are keyed by constant index instead: the fp16
scales and dequantized weights in `MatmulNbitsState`, `ZpUnpackCache`, and the
rearranged weights of `hip.mla_attention`.

### Additional Invariants

- `hip.get_constant` is never merged or reordered with another
  `hip.get_constant`; its memory effect guarantees this.
- All constants used by one op fit in the streaming buffers at the same time.
- A copy into a streaming buffer starts only after the last kernel that reads
  the buffer's previous window has completed.
- Streaming buffers change size only between calls.

### Steps

| Step | Change | Depends on | Status |
|------|--------|------------|--------|
| 8.0 | Benchmark host-to-device copy and zero-copy GEMV; decide whether to continue | - | Planned |
| 3 | Per-constant metadata, no behavior change | 8.0 | On hold, [#1914](https://github.com/ROCm/hip-ep/pull/1914) |
| 5 | Derived caches keyed by constant index | 3 | On hold, [#1947](https://github.com/ROCm/hip-ep/pull/1947), to be extended to `hip.mla_attention` |
| 8a | `hip-schedule-constants` and the failure path, no behavior change | 3 | Planned |
| 8b | Residency manager and dense window streaming | 5, 8a | Planned |
| 7 | Row accessor replaces the two disk gather wrappers | 8b | Planned |

Step 8b is done when a dense model larger than device memory runs with the same
greedy output as with all weights resident.

---

## Open Questions

- On a discrete GPU under Windows, does `hipMalloc` fail when device memory is
  full, and does pinned host memory count against the shared GPU memory limit?
- How should slots and pinned copies split the shared segment of an integrated
  GPU? More slots favor decode, more pinned copies favor time to first token.
- How long after a reclaim may a pool grow back?
- Does removing the routing readback from the slot cache pay for a device-side
  slot table?

---

## Related Documents

- [constant-handling-design.md](constant-handling-design.md) - Constant externalization, storage modes, and disk-resident gather tables
- [compiler-runtime-contract.md](compiler-runtime-contract.md) - Model metadata and `hipdnn_ep_constant_get`
- [pool-allocs-memory-planning.md](pool-allocs-memory-planning.md) - Pools, workspace, and the session transient arena
- [op-state-slots-design.md](op-state-slots-design.md) - Op-state slots that own the derived weight caches
