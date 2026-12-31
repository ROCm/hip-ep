<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# GPU memory planning and PoolAllocs

**Date:** 2026-07-24
**Document Type:** Design
**Status:** Implemented
**Related:** [pipeline_pass_menu.md](../pipeline_pass_menu.md), [compiler-runtime-contract.md](compiler-runtime-contract.md), [output-allocator-design.md](output-allocator-design.md), [constant-handling-design.md](constant-handling-design.md)

## Purpose

The compiler uses a session-owned GPU memory plan for transient intermediate tensors. It replaces function-local `memref.alloc` operations with views into one or more grow-on-demand byte pools, avoiding per-inference `hipMalloc`/`hipFree` traffic.

Three constraints shape the design:

1. **Steady-state inference performs no transient allocator calls.** Pools are reused across invocations.
2. **Memory grows to a high-water mark and does not shrink during the session.** A larger input shape may grow a pool after synchronizing the stream.
3. **Pool size and offset SSA must obey dominance.** In the single-block functions PoolAllocs accepts, dominance is textual order: a pool acquisition must follow every in-block dynamic-size definition it consumes and precede every allocation it replaces.

When all dynamic sizes can be computed before the earliest pooled allocation, the function uses one pool. When a size depends on a non-speculatable value produced later in the block, PoolAllocs creates another **dominance domain** with its own acquisition point and runtime buffer.

## Ownership model

- Pool memory belongs to `RuntimeState`, not to an inference call.
- `hip.get_pool(%ctx, %size) {domain_id = N}` obtains the backing buffer for a domain.
- Pool buffers grow on demand and are freed during session cleanup.
- Pooled `memref.alloc` operations become `memref.view` operations; matching per-allocation deallocations are removed.
- Graph outputs are not pooled. `hip-use-output-allocator` rewrites them to `hip.alloc_output`.
- Tiny host-written shape buffers are not pooled. `hip-materialize-host-scalars` redirects them to session-owned host-mapped scratch.

The default domain ID is zero and is omitted from textual IR. Additional domains print an explicit `domain_id`.

## Pipeline relationship

[pipeline_pass_menu.md](../pipeline_pass_menu.md) documents pass names and extension anchors. The order source of truth is `lib/Dialect/Hip/Transforms/Pipelines.cpp`; the passes immediately surrounding memory planning have distinct roles:

```text
... hip-infer-shapes
→ canonicalize → CSE
→ hip-split-duplicate-dps-inits
→ hip-resolve-tensor-dims
→ one-shot-bufferize
→ hip-loop-body-to-out-params
→ hip-use-output-allocator
→ hip-fix-loop-accumulator-offset
→ lower-affine → CSE → canonicalize
→ convert-linalg-to-loops
→ hip-materialize-host-scalars
→ hip-optimize-memrefs
→ hip-promote-strided-operands
→ hip-winograd-guard-inputs
→ hip-resolve-memref-dims
→ CSE → canonicalize
→ hip-hoist-alloc-size-arith
→ hip-pool-allocs
→ hip-resolve-pool-domain-conflicts
→ hip-collect-pool-metadata
→ convert-bufferization-to-memref
→ CSE → canonicalize
→ hip-lower-allocs
```

### Pool domains across outlined calls

`hip-pool-allocs` numbers domains independently in each function. An outlined
If or Loop body uses the caller's runtime pool array. Acquiring the same ID
can overwrite a live capture or invalidate an earlier view if the pool grows.
Scan switches to a separate array for its body and descendants.

`PoolLifetimeAnalysis` tracks the caller's base and aliases at each call.
Local packing and both domain passes follow `memref.distinct_objects`
operand/result pairs independently: each result still aliases its input.
The domain passes reject stored memref descriptors (including in helpers)
because a later reload has no SSA edge to the original descriptor. They
also reject unmodeled memref-producing uses of a pool or its aliases.

New outlined operations implement `HipOutlinedCallOpInterface`: return every
possible body from `getOutlinedCallees()` and report whether the driver switches
pool arrays in `usesIsolatedPool()`. Ordinary direct calls use MLIR's
`CallOpInterface` and inherit the active array. Indirect calls, unresolved
callees, unmodeled function references and nested pool isolation are rejected.

`hip-resolve-pool-domain-conflicts` preserves safe IDs and the entry's pool
summary. For a conflict it chooses an ID legal at every call site and verifies
the complete assignment before rewriting. Sizes and view offsets do not change.
The first placement prefers capacity common to incoming paths, including
fixed requests from earlier unconditional calls. To break ties, a second
pass over the conflicts estimates retained capacity if all reachable bodies
run. It sums the largest static request per ID separately for each entry
point and runtime array. This lets alternating arms and sequential loops
reuse an ID without assuming that an untaken arm or zero-trip loop paid
for it. This is a greedy estimate, not a bound on dynamic sizes or peak
GPU memory.
Even one live view protects a whole domain, which can increase retained memory.
Splitting a partially live caller domain is not implemented: it could also
prevent reuse within the caller.

Conflict resolution runs by default in the EP and compiler pipelines.
For diagnosis only, set the EP provider option `resolve_pool_domain_conflicts=0`
or pass `resolve-pool-domain-conflicts=false` to `--onnx-to-hip-pipeline` or
`--hipdnn-pipeline`. This restores independent local planning and can produce
incorrect results. The EP records the setting explicitly, including when
resolution is enabled. It rejects cached artifacts and EPContext models if
the setting is missing or differs from the session. Recompile legacy artifacts
before loading them. A custom `HIPDNN_EP_PIPELINE` still controls its own pass
list.

`hip-verify-pool-domains` checks a plan without changing it. Base addresses
used only in equality or inequality checks by allocation lowering remain live
through those comparisons. Other pointer uses are treated as potential escapes.

```sh
hip-mlir-opt test/lit/Pipeline/if-pool-lifetime.mlir \
  --onnx-to-hip-pipeline --hip-verify-pool-domains
```

On Linux, lit runs the CPU probe when `mlir-translate` and `clang` are
available. Linux CI requires them via `--param=require_pool_domain_probe=1`.
To run it directly, put those tools and `hip-mlir-opt` on `PATH`
and run `python3 test/lit/Inputs/run_pool_domains.py`. The driver checks both the
original overwrite and the corrected results using host-backed pools.

### Correctness and ABI preparation

`hip-promote-strided-operands` materializes identity-layout temporaries for non-identity-layout DPS-input memrefs. Selecting by interface covers HIP and plugin runtime consumers without coupling the pass to a dialect or operation-name prefix. The pass must run before pooling so its temporaries become pool views. When a floating-point input may be dense at runtime, the copy runs under `scf.if` only when `hip.is_contiguous` fails, and the consumer reads `arith.select(dense, hip.contiguous_alias(source), temporary)`. This needs proof that the consumer does not write the source: one of the two buffers must be a local `memref.alloc` and the other a different buffer of known origin. A function argument read while writing another argument or a `hip.alloc_output` is always copied, because the caller may bind both to one buffer. So is an argument read by a guarded `hip.winograd_conv`, whose input must be pooled anyway. Liveness follows both arms through the view-like alias and the select view-flow model, so the source and the temporary each stay live through the consumer.

`hip-winograd-guard-inputs` copies the input of a guarded `hip.winograd_conv` into a fresh entry-block allocation when the input is not already backed by one (a function argument, `hip.alloc_output`, a global, host scratch). It runs after promote-strided and before pooling, so the copy becomes a pool view and the kernel's guard-byte reads stay inside the pool slack described under [Compiler/runtime contract](#compilerruntime-contract).

`hip-use-output-allocator` must run before pooling so returned buffers are rewritten to runtime-owned `hip.alloc_output` operations rather than absorbed into the transient pool. The production pipeline intentionally omits ownership-based buffer deallocation because every transient is pooled and outputs are runtime-owned. See [output-allocator-design.md](output-allocator-design.md).

`convert-linalg-to-loops` must run before host-scalar materialization: a rank-zero `linalg.fill` must become `memref.store` before the host-I/O candidate scan.

`hip-materialize-host-scalars` must run before OptimizeMemRefs so buffer reuse cannot hide host-accessed candidates. See [Host scalar scratch](#host-scalar-scratch) for the placement rules.

### Pool-quality preconditions

After bufferization, `lower-affine` exposes affine products to arithmetic
canonicalization before `hip-optimize-memrefs` compares dynamic sizes. For
example, lowering an affine `s * 16` enables the upstream signed-division fold
`(s * 16) / 16 -> s`, which can also remove a redundant broadcast select.
This normalization must precede buffer reuse: allocations merged across
multiple operations acquire longer live intervals that later pool planning
cannot split. The separate late `lower-affine` remains necessary for affine
operations introduced by strided-metadata expansion.

`hip-resolve-memref-dims` folds post-bufferization `memref.dim` queries through view chains to root-buffer dimensions. These views may be created by bufferization or operand promotion, so this pass runs after both.

For `memref.collapse_shape`, a constant-axis query becomes the product of the
source dimensions in that axis's reassociation group. A singleton group uses
its source dimension directly. Further dimension folds can recover explicit
subview sizes or expand-shape operands. This removes false dependencies on
late buffer views without changing their offsets or strides. Dynamic-axis
queries remain unchanged. The rule uses descriptor sizes, not frontend names
or tensor payload reads.

The following CSE removes repeated size queries exposed by late allocation and
view rewrites. Canonicalization then folds identities exposed by CSE, such as
`select(c, d, d) -> d`. Folding must precede pool planning to recover reuse:
the redundant select's later definition can otherwise open a separate domain
even when buffer lifetimes do not overlap.

`hip-hoist-alloc-size-arith` moves each pure dynamic-size producer before the
earliest used allocation its operands permit. Reads and non-speculatable
operations remain fixed, but their pure consumers can move before later
allocations. For example, a division by a positive constant can move directly
after a late shape read and before a temporary whose storage the divided-size
buffer can reuse. This avoids unnecessary pool domains without moving reads
or assuming equality between unrelated dimensions.

The pass plans in SSA order before moving operations. Each producer carries
the index of the first permissible allocation anchor; a consumer takes the
maximum of its operands' indices. This avoids invalidating and recomputing
MLIR's block ordering after every move, with expected linear work in the
block size and visited operand edges.

These preconditions preserve correctness when omitted, but omission may create
more dominance domains and increase peak memory.

Pre-bufferization `hip-resolve-tensor-dims` serves a related purpose for tensor reshape chains. It lets upstream reification and canonicalization reduce `tensor.dim` queries before they become memref-level size arithmetic. Coverage of standard tensor reshape operations requires `tensor::registerInferTypeOpInterfaceExternalModels` on the dialect registry.

## PoolAllocs algorithm

PoolAllocs operates on a single-block `func.func` whose first argument is `!hip.context`.

Input contract:

- only used `memref.alloc` operations that are direct children of the entry block are candidates;
- unused allocations are ignored;
- allocations nested inside region-bearing operations are not pooled by the enclosing function's pass;
- a single used allocation remains a valid candidate.

### Phase 1: liveness

For each used `memref.alloc`, compute:

```text
[definition index, last transitive aliased use]
```

`BufferViewFlowAnalysis` follows view-like aliases, including `arith.select` through an externally registered view-flow model. Deallocation operations are not treated as data uses. Nested-region users are mapped to their enclosing entry-block operation; users that cannot be mapped are conservatively treated as live to block end.

Two allocations may share an address range only when their intervals do not overlap.

### Phase 1.5: dominance domains

Allocations are processed in textual order. An allocation joins the most recent domain for which one insertion point can:

- follow every in-block dynamic-size definition used by the domain; and
- precede every allocation in the domain.

If no existing domain is feasible, a new domain is created. Domain count is unbounded; an unusually high count emits a performance advisory rather than failing compilation.

Minimal two-domain example:

```mlir
%n = memref.dim %arg, %c0
%a = memref.alloc(%n) : memref<?xf16>       // domain 0
// ...
%late = memref.load %host_shape[%c0] : memref<1xindex>
%b = memref.alloc(%late) : memref<?xf16>    // domain 1
```

`%late` cannot move above `%a` because it reads mutable memory. No one insertion point can follow `%late` while preceding both allocations, so `%b` opens a second domain.

### Phase 2: static and dynamic split

Each domain is partitioned into:

- fully static allocations, whose byte sizes are compile-time constants;
- dynamic allocations, whose byte sizes depend on runtime SSA values.

Byte sizes use the storage width of the element type (`getStorageBitWidth`): `i1` occupies one byte per element because the runtime ABI and kernels address bools that way, while other sub-byte types keep their packed width.

### Phase 3: static packing

Static allocations use greedy best-fit gap packing in byte space. Allocations with disjoint lifetimes may reuse the same offset.

### Phase 4: dynamic packing

Dynamic allocation size is:

```text
staticFactor × product(dynamic dimension SSA values)
```

where `staticFactor` is the element byte width multiplied by all static dimensions.

With `lifetime-only=true`, each allocation forms a group. The pass assigns a
group to the first slab whose existing groups have no overlapping member
lifetimes, or creates a new slab. Groups in a slab share its base. The slab
width is the runtime maximum of their footprints, rounded to pool alignment
when required.

With `lifetime-only=false`, allocations with SSA-identical ordered dynamic-size
operands and alignment-multiple `staticFactor`s are best-fit-packed into groups
before the same slab assignment. Non-alignment-multiple allocations use
first-fit bins keyed by `{staticFactor, dynamic operands}`.

The modes differ in packing granularity. For a common factor `F`, one
allocation of size `512*F` that is disjoint from two mutually overlapping
allocations of size `256*F` requires `768*F` bytes in lifetime-only mode and
`512*F` bytes in grouped mode.

### Phase 5: IR emission

For each domain, the pass emits:

- dynamic size arithmetic;
- one `hip.get_pool`;
- offset arithmetic;
- one `memref.view` per original allocation.

The domain pool size is:

```text
static prefix
+ sum(dynamic slab runtime widths)
+ sum(small-bucket aligned size × bin count)
```

Each original allocation is replaced at its original position, preserving its dynamic dimensions and memref type.

A domain with no dynamic groups and a zero-byte static prefix emits no `hip.get_pool` because there is nothing to reserve. Multi-domain metadata still records a zero static prefix for that domain when present.

`hipdnn.buffer_offsets` records `-1` when a view offset is runtime SSA; non-negative values are compile-time byte offsets within the allocation's domain.

## Empty and single-allocation functions

- A function with no body blocks (`funcOp.empty()`) is left unchanged and records no pool attributes.
- If the entry block has no used `memref.alloc` candidates—because it has no allocations or every allocation is unused—PoolAllocs records zeroed legacy pool attributes on the function and makes no IR replacement.
- A single used allocation is still pooled. Leaving it to lower as an unsupported per-inference device allocation is not a valid fallback.

## Compiler/runtime contract

PoolAllocs records these attributes on each function it plans. It is a per-function pass, which MLIR runs in parallel, so it must
not write the module that sibling threads share. After conflict resolution, `hip-collect-pool-metadata` copies `@main_graph`'s attributes
onto the module (dropping any that `@main_graph` lacks), and removes the per-function copies, so only the module copy reaches
`generate-interface`:

| Attribute | Meaning |
|---|---|
| `hipdnn.pool_size` | Domain 0 static prefix; dynamic contributions live only in SSA feeding `hip.get_pool` |
| `hipdnn.buffer_count` | Total pooled allocation count |
| `hipdnn.buffer_offsets` | Constant offset, or `-1` when offset is runtime SSA |
| `hipdnn.domain_count` | Number of domains; emitted only for multi-domain functions |
| `hipdnn.pool_sizes` | Per-domain static prefixes |
| `hipdnn.buffer_domains` | Domain ID for each pooled allocation |

The pool attributes are MLIR code-generation inputs, not fields in `schemas/model_metadata.fbs`. `generate-interface` emits `hipdnn_ep_pool_init` only when all three legacy attributes are present and `hipdnn.pool_size > 0`, and rejects a summary whose `hipdnn.buffer_count` differs from the number of `hipdnn.buffer_offsets` entries. At run time only `hipdnn.pool_size` is used (it sizes pool 0 eagerly); the count and offsets are stored, and their only reader, `hipdnn_ep_get_buffer_from_pool`, is never called. Dynamic contributions are handled by the size operands on `hip.get_pool` during `inference_compute`.

Pool behavior is therefore carried by generated LLVM IR plus `RuntimeState`, not by the FlatBuffers metadata blob. The optional multi-domain attributes are diagnostic/code-generation metadata; runtime domain selection comes from each lowered `hip.get_pool` call's `domain_id`.

Each `hip.get_pool` lowers to:

```c
void *hipdnn_ep_get_pool_base(RuntimeState *state,
                              int domain_id,
                              size_t needed_size);
```

The runtime maintains grow-on-demand arrays of pool bases and capacities. Domain 0 is initialized eagerly when it has a static prefix; higher domains allocate lazily on first use. A zero-byte request is promoted to one byte before calling HIP.

When a domain grows, the runtime synchronizes the session stream, frees that domain's old buffer, allocates the new capacity, and leaves other domains untouched. Pools never shrink.

Every pool allocation, in `hipdnn_ep_pool_init`, `hipdnn_ep_get_pool_base` and the Scan-body pool set, carries 256 bytes of slack before and after the usable range (`kPoolGuard`, through the `pool_alloc`/`pool_free` helpers in `lib/Runtime/hipdnn_ep_runtime_state.cpp`); the stored pool base points past the leading slack. The Winograd conv kernel reads up to 16 bytes around its input (see [winograd-conv.md](winograd-conv.md#guard-bytes)), so a buffer at either end of a pool must still have readable memory beyond it. Reads that land in a neighbouring buffer inside the pool are harmless because the kernel discards those columns. The slack costs 512 bytes per pool and keeps the base 256-byte aligned.

`hipdnn_ep_get_buffer_from_pool(state, index)` remains the legacy domain-zero accessor for compile-time offsets. Multi-domain dynamic paths use `hipdnn_ep_get_pool_base`.

`hip.get_pool` carries an Allocate memory effect for the returned memref.

### Pool bounds declared at entry

A domain whose size depends on a runtime value is acquired in the middle of the graph, after other consumers have already sized themselves from free device memory. `hip-declare-pool-bounds` runs after PoolAllocs and emits `hip.declare_pool(%ctx, %bound) {domain_id = N}` at the entry of `@main_graph` for every domain whose size has an upper bound there. It evaluates the size arithmetic on upper bounds: input dimensions and constants bound themselves, and a readback clamped by `arith.minsi` with an input dimension is bounded by that dimension. A domain without a derivable bound gets no declaration and keeps the lazy behavior above. Pools in outlined If, Loop, and Scan bodies are not declared.

The op lowers to `hipdnn_ep_declare_pool_bound(state, domain_id, bytes)`, which records the bound for the current inference and allocates nothing. `hipdnn_ep_state_pending_pool_bytes` sums what the declared domains can still ask for beyond their current capacity. A bound can exceed the real size: a clamp by the attention mask length, for example, covers the whole context even in a decode step.

The QMoE slot cache subtracts the pending bytes from its default budget, but always keeps enough for one pool of `num_experts` slots. On an integrated GPU under Windows it also subtracts them from the pinned-copy budget and from the check before each node is pinned.

## Session transient arena

Pools, the workspace, and runtime op scratch (QMoE, convolution, GQA adapters,
and similar) are sized lazily: most of them first reach their full size during
the first inference. By then the host application has usually made its own
long-lived device allocations, such as a KV cache. On devices where device
memory has regions with different performance (for example a carve-out
followed by slower overflow memory), the placement of these transients then
depends on allocation order rather than on how hot they are.

To make placement independent of that order, `hipdnn_ep_state_create` reserves
one device allocation per `RuntimeState`, the transient arena, immediately
after uploading the constants blob. The constants keep the first placement;
the arena is next, ahead of anything the host allocates after session
creation.

Every session-owned device transient goes through
`hipdnn_ep_state_device_alloc` / `hipdnn_ep_state_device_free`
(`runtime_state_internal.h`):

- Requests are served first-fit from the arena in 4 KiB-aligned blocks; freed
  blocks coalesce with their neighbours (`lib/Runtime/transient_arena.h`).
- A request that does not fit falls back to `hipMalloc`, so an undersized arena
  only loses the placement guarantee for the overflow, never correctness.
- Returning an arena block calls `hipDeviceSynchronize`, matching the implicit
  synchronization of `hipFree`, because the block can be handed to new work
  immediately.
- If reserving the arena fails, the session runs without one.

Allocations that live for the whole session and whose size comes from a
memory budget rather than from the graph are allocated with `hipMalloc` /
`hipFree` directly. Today these are the QMoE expert slot pools and resident
expert tables (`real/qmoe_expert_cache.cpp`), sized from free device memory or
`qmoe_expert_gpu_budget_mb` and charged to the process device budget. They are
not transients, so they do not go through the transient arena. Resident tables
stay allocated until `hipdnn_ep_state_cleanup`. Slot pools can shrink: when
`hipdnn_ep_state_device_alloc` or `hipdnn_ep_state_reserve_device_bytes` fails,
the cache frees the largest slot pool that the running QMoE does not use, the
request is retried, and the pool is rebuilt smaller the next time one of its
QMoEs runs. On an integrated GPU under Windows, pinned host memory and device
allocations past the carve-out share the adapter's shared system memory
segment, and filling it fails kernels and copies with
`hipErrorLaunchFailure` instead of failing the allocation. There, a state with
a slot cache also treats a charge as refused when it would leave less than 512
MiB of that segment and the carve-out has no room for it, and reclaims the
whole shortfall so the rebuilt pool leaves that margin free. The carve-out
counts only for requests that leave 512 MiB of it free. It stops counting once
one of the state's allocations has gone to the shared segment, because HIP can
place later ones there too, until a reclaim lowers the carve-out usage. An
allocation that still ends up in the segment and overfills it, for example
after a spill of ORT's own allocations that the runtime does not track, cannot
be undone: HIP fails later calls with `hipErrorLaunchFailure` whatever is
freed. The runtime reports it and fails the request without retrying, and the
process has to be restarted. With little of the segment left, the usage
counters may not show the overfill, and then a later call fails instead. A
reclaimed pool only makes room there once the segment's measured usage drops;
when no pool is left to free, a required charge may use the margin and fails
only when the segment cannot hold it. A reclaim there also stops the background
pinning of expert tables. Freeing one pool may not lower it, because the pool
was in the carve-out or because HIP keeps it cached until the next one is
freed, so one request can reclaim several pools. The last planned pools go
first, since the carve-out fills before the shared segment. A freed pool is
rebuilt only as large as the measured headroom allows after leaving 1 GiB and
the pending pool bytes, or as the carve-out has room for besides those bytes
when that is more; otherwise its nodes move to another pool. The first
offloaded QMoE call allocates its workspace before the cache sizes itself from
free device memory.

Required runtime allocations can also reclaim idle slot pools from other
sessions on the same device. Requests larger than the entire process budget
fail before reclaiming pools. On OOM, the ORT HIP allocator drains its idle
device buffers and drops optional growth headroom for large requests before
reclaiming expert pools. MatMulNBits uses session workspace for dequantization
when the selected kernel needs it. The transient arena, optional grouped
MatMulNBits scratch, and GEMM and MatMulNBits tuning workspace skip reclamation.
Reclaim leaves the pinned host tables and upload pipeline in place.

The arena is released in `hipdnn_ep_state_cleanup` after every transient and
before the constants blob.

Sizing, highest precedence first:

| Source | Meaning |
|---|---|
| Provider option `transient_arena_mb` | Arena size in MiB; `0` disables it |
| `HIPDNN_EP_TRANSIENT_ARENA_MB` | Same, process-wide |
| Default | 128 MiB when the constants blob is at least 256 MiB, otherwise no arena |

Explicit sizes are clamped to 4096 MiB; malformed values are reported and keep
the default. Models with small constants get no arena by default, because
their transients are small and the reservation would only cost memory.

With `HIPDNN_EP_DEBUG=1`, each session logs its allocations and, at teardown,
a summary line:

```text
[ARENA] state=... arena_mb=128.0 arena_hwm_mb=112.5 transient_hwm_mb=112.5 hits=... misses=0 miss_mb=0.0
```

`transient_hwm_mb` is the peak of all live session transients, arena and
fallback combined; it is the size at which the arena would have served every
request. Non-zero `misses` means the arena was too small for this workload.

GPU-free coverage of the offset allocator: `test/runtime/test_transient_arena.cpp`.

## Host scalar scratch

`hip-materialize-host-scalars` selects static allocations of at most 16 elements
with host reads or writes through supported aliases. Float buffers also need a
HIP consumer. Placement precedes buffer reuse: merging a candidate into a larger
allocation can put it above the size limit and leave its host accesses targeting
device memory.

Small copy-filled integer buffers with an explicit readback also qualify when
their aliases are bounded and their backend readers support mapped inputs. This
avoids extra device-pool storage when early placement separates them from
host-written buffers. Copies and payload accesses stay in their original order.

A host load that may follow an async copy or HIP op on the slot becomes a
synchronized `hip.readback_scalar`. A slot allocated inside a loop with such
writers is preceded by `hip.stream_wait`: each iteration reuses the same slot,
so its host accesses would otherwise race with the previous iteration's
pending work. Loops include repetitive regions such as an `scf.for` body and
`cf.br`/`cf.cond_br` cycles. Outlined `hip.loop` and `hip.scan` bodies,
functions referenced inside a loop, and every function they reference, count
as loop-local: they run once per iteration without waiting on the stream in
between. For a slot allocated outside a loop that has such queued work, a host
store inside the loop is preceded by `hip.stream_wait`, and a host load inside
it becomes a readback when the slot has an async writer. A `memref.reshape` with a dynamic result that takes its shape from
such a slot after an async write is also preceded by `hip.stream_wait`, because
its lowering loads the extents on the host.

All selected allocations in a function share one `hip.get_host_scratch` buffer. Their offsets are aligned to 64 bytes, independently of PoolAllocs' default 256-byte alignment.

Functions without `!hip.context` as argument zero are skipped.

HIP-to-LLVM tracks scalar values by scratch byte range. Writes invalidate
overlapping values. A removed wait never clears pending GPU accesses. Unknown
aliases, effects, calls, or control flow retain every readback in the function.
Backend-registered `RuntimeAccessOpInterface` models establish stream ordering
and mapped-input support; memory effects describe the accesses. Plugin overrides
invalidate the native contract. An override consuming scratch-derived storage
is rejected if placement relied on its mapped-input support.

This analysis can replace scalar and dimension readbacks, or supply a GQA host
length for batch one. GPU inputs and the final inference wait stay unchanged.
GQA and its opt-in Ring path accept an explicit host-length presence flag.
When `hip.gqa` carries `uniform_seqlens_k`, its `seqlens_k` is a device
broadcast of one length, so the analysis proves the host-written
`total_seq_len` instead and the lowering passes `total_seq_len - 1`.
Without a proven value, the runtime retains its existing readback path.
`--convert-hip-to-llvm='report-host-scalars=true'` reports the forwarded count
or the reason the analysis was rejected, including in Release builds.

## Diagnostics and tests

Hard failures include:

- a multi-block function;
- missing `!hip.context` argument zero;
- invalid alignment;
- inability to place dynamic size arithmetic or pool acquisition despite domain partitioning.

`hip-hoist-alloc-size-arith` silently skips multi-block functions, while PoolAllocs fails on them. Both passes consider only entry-block allocations.

More than eight domains emits a non-fatal performance remark. Recommended triage, broader than the text of that remark:

1. `hip-infer-shapes` and the following canonicalize/CSE;
2. pre-bufferization `hip-resolve-tensor-dims` and tensor InferType external-model registration;
3. post-bufferization `hip-resolve-memref-dims` and the following CSE/canonicalize;
4. `hip-hoist-alloc-size-arith`;
5. remaining non-speculatable runtime dependencies.

LLVM statistics report allocation, domain, dynamic slab, small-bucket, and
small-bin counts; static excess bytes; comparable dynamic coefficient excess;
and small-bucket excess bins.
`--hip-pool-allocs='emit-fragmentation-report=true'` emits per-domain remarks
without changing IR. The dynamic coefficient comparison is numeric only when
all groups share one runtime factor and every effective slab-width coefficient
is alignment-multiple. Otherwise the remark states why the coefficient is
unavailable.

Primary regression coverage:

- `test/lit/Dialect/hip-pool-allocs.mlir`
- `test/lit/Dialect/hip-pool-allocs-multi-domain-metadata.mlir`
- `test/lit/Dialect/hip-pool-allocs-many-domains.mlir`
- `test/lit/Dialect/hip-pool-allocs-dynamic-binning.mlir`
- `test/lit/Dialect/hip-pool-allocs-lifetime-only.mlir`
- `test/lit/Dialect/hip-pool-allocs-fragmentation-report.mlir`
- `test/lit/Dialect/hip-pool-preconditions.mlir`
- `test/lit/Transforms/declare-pool-bounds.mlir`
- `test/lit/Dialect/hip-resolve-tensor-dims.mlir`
- `test/lit/Dialect/hip-resolve-memref-dims.mlir`
- `test/lit/Dialect/hip-hoist-alloc-size-arith.mlir`
- `test/lit/Dialect/hip-materialize-host-scalars.mlir`
- `test/lit/Pipeline/pipeline-pool-lower.mlir`
- `test/lit/e2e/test_mlp_model.mlir`

`test/lit/Pipeline/output-allocator-dealloc.mlir` separately characterizes the
historical interaction if ownership-based deallocation is reintroduced; it is
not a production-pipeline test.

## Current limitations

- PoolAllocs requires single-block functions.
- Pools in separate domains cannot share storage.
- Static-prefix and dynamic regions do not share offsets.
- Dynamic reuse is limited to whole allocations in lifetime-only mode, whole
  groups in grouped mode, and allocations with identical
  `{staticFactor, dynamic operands}` keys in grouped-mode bins.
- Pool alignment defaults to 256 bytes.
