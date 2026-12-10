<!--
Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
Licensed under the MIT License.
-->
# Compiler–Runtime Contract

**Date:** 2026-03-05
**Document Type:** Design
**Status:** Draft
**Related:** [constant-handling-design.md](constant-handling-design.md), [morphizen-ep-integration.md](morphizen-ep-integration.md)

---

## Table of Contents

- [Overview](#overview)
- [Schema: Single Source of Truth](#schema-single-source-of-truth)
- [Embedding Mechanism](#embedding-mechanism)
- [Current Fields](#current-fields)
- [Generated-Code Runtime Inputs](#generated-code-runtime-inputs)
- [Inference Failure Propagation](#inference-failure-propagation)
- [Consumers](#consumers)
- [Design Principles](#design-principles)
- [Related Documents](#related-documents)

---

## Overview

`schemas/model_metadata.fbs` is the **single source of truth for serialized
model metadata** shared with artifact loaders and external consumers. It does
not contain every compile-time value passed to runtime functions by generated
LLVM IR. Transient memory planning is the canonical generated-code-only
contract; see [Generated-Code Runtime Inputs](#generated-code-runtime-inputs).

```
  Compiler (GenerateInterface pass)
        │
        │  serializes model_metadata into:
        │    __metadata_blob  (binary, for runtime)
        │    __metadata_json  (text, for inspection)
        ▼
  ┌───────────────────────────────────────────┐
  │            model.bc (bitcode)             │
  │  __metadata_blob       (internal)         │  ← baked into bitcode data
  │  __metadata_json       (internal)         │  ← human-readable copy
  │                                           │
  │  inference_init(out_state, fs, config)    │  ← public API
  │  inference_get_metadata_json()            │  ← public API
  └───────────────────────────────────────────┘
        │
        │  LlvmIrJit parses bytes → llvm::orc::LLJIT codegen
        │  inference_init reads __metadata_blob directly
        │  (same LLVM module — hidden from public API)
        ▼
  Runtime (EP DLL hosts the JIT)
```

This contract is **format-independent**. The same metadata blob, the same
`inference_*` / `hipdnn_ep_runtime_begin_compute` symbols, and the same JSON
mirror are produced for both artifact formats
(`CompilationOptions.output_mode`):

- **LLVM IR** (default): the symbols are JIT-resolved by `LlvmIrJit` in-process.
- **Native**: the same symbols are exported from the per-model `.dll`/`.so` and
  resolved via `morphizen::Plugin` (`GetProcAddress` / `dlsym`). The runtime is
  merged into the module at producer time so `hipdnn_ep_runtime_begin_compute`
  is present in the native artifact too.

The EP selects the loader from `mlir_metadata::Metadata.artifact_format` before
opening the artifact. `NATIVE` is available only when the EP is built with
`-DHIPDNN_EP_ENABLE_NATIVE_ARTIFACTS=ON` (default `OFF`); otherwise session
setup throws `std::runtime_error`. See [native-vs-ir-comparison.md](../native-vs-ir-comparison.md).

`Metadata.rocmlir_arch` records what the embedded rocMLIR code objects were
built for, not only the GPU arch: it is `hip::compiler::rocMlirArtifactTarget()`
of the session's rocMLIR settings (provider options `rocmlir` /
`rocmlir_autotune` over `HIPDNN_EP_ROCMLIR` / `HIPDNN_EP_ROCMLIR_AUTOTUNE`, see
[compilation-options.md](compilation-options.md#rocmlir-selection)),
which is empty when rocMLIR was off, the arch with an
`+autotune=<space>` suffix when rocMLIR benchmarked perfConfigs
(`gfx1151+autotune=quick`, `gfx1151+autotune=full`), and the arch alone when
`HIP_ROCMLIR_SKIP_BENCHMARKING` compiled the default perfConfig (`gfx1151`).
There is no `+lut=` fingerprint. A non-empty `rocmlir_autotune` /
`HIPDNN_EP_ROCMLIR_AUTOTUNE` skips the shipped `tools/problem-cache/lut/*.fb`; when it is unset, the shipped
table is consulted before the search. Either table answers only for an
identical problem string. A miss borrows the nearest measured tile of the same
kernel kind only when nearest-config lookup is on:
`HIPDNN_EP_ROCMLIR_NEAREST_CONFIG=1` in either binary, or
`--enable-nearest-config` on `hip-rocmlir-compiler`. It is off by default, and
the artifact suffix does not record it. `hip-rocmlir-compiler` still honors
`--enable-problem-cache-rw` ahead of the search.
The flag names a LUT JSON file (the document it writes) and merges the
compile's search winners back into it; a file it would refuse to rewrite stops
the compile before it starts; an external `.fb` is never accepted. The
provider's counterpart of the flag is
`HIPDNN_EP_ROCMLIR_PROBLEM_CACHE_RW=<file.json>`, which reads and updates the
file the same way, except that a file it cannot use or update is reported and
the compile still succeeds. The variable is ignored, with a message, when autotune is off.
`hip-rocmlir-compiler` and
the ONNX Runtime provider both read the skip variable: unset or `0`
benchmarks. A present empty value skips, and so does any other value. Autotune
otherwise runs for a rocMLIR session. Unset `HIPDNN_EP_ROCMLIR_AUTOTUNE`
selects `quick`. `quick`, `full`, and `exhaustive` are the only accepted
values; anything else warns and stays on quick.
That tool writes LLVM bitcode; it does not stamp `Metadata.rocmlir_arch`.
The perfConfig a kernel was tuned to is baked into its code object, so a tuned
and an untuned artifact are not interchangeable even on the same GPU.
Every rocMLIR kernel carries `rock.num_cu` when a compute-unit count is known.
The arch and the count come from the same device: the calling thread's current
HIP device, the one the runtime dispatches to (`multiProcessorCount`, WGPs on
RDNA). There is no override: the device's count is used only when the device
is the target arch; with `ROCK_ARCH` naming another chip (or no device) the
count is not set (0) and rocMLIR assumes the arch's minimum, so a count read
from one chip never tunes, or keys the problem cache for, another. The count
changes the tile grouping and which split-K variants the tuning space holds,
and it is the second field of every problem-cache key, so a known count adds a
`+cu=<n>` suffix (`gfx1151+autotune=quick+cu=20`). Full and
exhaustive tuning add split-K variants of every tile
(`rock.enable_splitk_for_tuning`) only with `HIPDNN_EP_ROCMLIR_SPLITK=1`, which
adds `+splitk` to those spaces; quick tuning always searches the quick list as
is, including its split-K entries. A split-K candidate is timed with
the zero fill of its output, as at inference.
`HIPDNN_EP_ROCMLIR_NO_STANDALONE_ELEMENTWISE` adds a `+no-standalone-ew` suffix
after that, because it changes which ops run as rocMLIR kernels
(`gfx1151+autotune=quick+cu=20+no-standalone-ew`). A `+attention` suffix follows
when attention merges (the default), as `+attention-f32=<bytes>` when f32
attention merges above that score size
(`resolveRocMlirAttentionF32MinScoreBytes`). Whether and where attention was
fused is baked into the code objects the same way.
`HIPDNN_EP_ROCMLIR_NO_ATTENTION` drops the suffix, so artifacts built before
the attention merge, which have unfused attention, match only such a session.

The model cache / EPContext identity is derived from the graph alone, so the EP
refuses to load an artifact whose recorded value differs from the current one;
delete the cache and recompile after changing GPUs, or toggling
`HIPDNN_EP_ROCMLIR`, `HIP_ROCMLIR_SKIP_BENCHMARKING`,
`HIPDNN_EP_ROCMLIR_AUTOTUNE`, `HIPDNN_EP_ROCMLIR_SPLITK`,
`HIPDNN_EP_ROCMLIR_NO_ATTENTION`, or
`HIPDNN_EP_ROCMLIR_ATTENTION_F32_MIN_SCORE_BYTES`. Compilation fails outright
if autotune is on but no HIP device could be reached, so the suffix never
claims tuning that did not happen.

`HIPDNN_EP_ROCMLIR_AUTOTUNE_BENCH` selects how candidates are timed and is not
part of the suffix: both modes search the same space and record the same kind
of artifact. `adaptive` (default) is MIGraphX's `adaptive_topk_benchmark`: a
short coarse pass over every candidate, then bundled launches for the ten
fastest within 4x of the best (see `include/hip/Compiler/RocMlir/AdaptiveBenchmark.h`).
`simple` gives every candidate 20 warmup and 100 timed launches. Benchmark
inputs hold generated data (floats in [-1, 1), small integers), not zeros.

---

## Schema: Single Source of Truth

`schemas/model_metadata.fbs` defines the schema compiled by FlatBuffers into
`__metadata_blob`. The compiler writes the blob from MLIR module attributes;
the runtime reads it directly.

```
table HipModelMetaInfo {
  version:            int32 = 1;
  constants_filename: string;
  constants:          [ConstantInfo];
  input_count:        int64;
  output_count:       int64;
  inputs:             [TensorInfo];
  outputs:            [TensorInfo];
  // ...
}
```

See [Current Fields](#current-fields) for the purpose of each field.

---

## Embedding Mechanism

The `GenerateInterface` pass (`lib/Dialect/Hip/Transforms/GenerateInterface.cpp`)
builds the FlatBuffers blob from MLIR module attributes and emits two globals
into the LLVM module with **internal linkage** (not visible to JITted callers
outside `model.bc`):

| Global | Content | Linkage |
|--------|---------|---------|
| `__metadata_blob` | FlatBuffers binary bytes | Internal |
| `__metadata_json` | Human-readable JSON representation | Internal |

Both are compile-time constants baked directly into the bitcode's data section
and end up in JITted memory after ORC codegen. No file I/O is needed to access
them at runtime.

The generated `inference_init` accesses `__metadata_blob` directly — they are
in the same LLVM module and JITted together. This is entirely hidden from the
public interface.

### inference_get_metadata_json

`inference_get_metadata_json()` is a public export that returns a pointer to
`__metadata_json`. The caller must not free the pointer. Safe to call from
multiple threads.

```c
const char* inference_get_metadata_json(void);
```

The JSON mirrors the FlatBuffers schema. `constant_sizes` is included for
external consumers; `constant_offsets` is omitted (internal to the runtime).
Dynamic dimensions are encoded as `-1`.

```json
{
  "version": 1,
  "constants_filename": "constants.bin",
  "constant_sizes": [int64, ...],
  "input_count": int64,
  "output_count": int64,
  "inputs":  [ { "shape": [int64, ...], "element_size": int64 }, ... ],
  "outputs": [ { "shape": [int64, ...], "element_size": int64 }, ... ]
}
```

---

## Current Fields

| Field | Type | Purpose |
|-------|------|---------|
| `version` | `int32` | Schema version |
| `constants_filename` | `string` | Name of the constants file to open via `fs` |
| `constants[i].size` | `int64` | Byte size of constant `i` |
| `constants[i].offset` | `int64` | Byte offset of constant `i` in the constants file |
| `constants[i].disk_resident` | `bool` | Constant `i` is read on demand from its `FileRefSource`; it has no GPU copy |
| `input_count` | `int64` | Number of model inputs the graph reads. An unread function argument is omitted |
| `output_count` | `int64` | Number of model outputs |
| `inputs[i].shape` | `[int64]` | Tensor dimensions of input `i`; `-1` = dynamic |
| `inputs[i].element_size` | `int64` | Bytes per element of input `i` |
| `outputs[i].shape` | `[int64]` | Tensor dimensions of output `i`; `-1` = dynamic |
| `outputs[i].element_size` | `int64` | Bytes per element of output `i` |

---

## Generated-Code Runtime Inputs

Some compiler/runtime coupling is encoded directly in generated LLVM calls
rather than serialized in `model_metadata.fbs`. These contracts are internal to
the compiled model and are documented by the design that owns the lowering.

Pool planning is the canonical example:

- `hip-pool-allocs` writes `hipdnn.pool_size`,
  `hipdnn.buffer_count`, `hipdnn.buffer_offsets`, and optional
  multi-domain attributes on the MLIR module.
- `generate-interface` consumes the legacy attributes at compile time and emits
  `hipdnn_ep_pool_init` only when all three are present and
  `hipdnn.pool_size > 0`.
- Each `hip.get_pool` lowers directly to
  `hipdnn_ep_get_pool_base(state, domain_id, needed_size)`.
- None of the `hipdnn.pool_*` or `hipdnn.buffer_*` attributes are fields in the
  FlatBuffers schema or the JSON mirror.

The generated LLVM IR plus `RuntimeState` therefore carry pool behavior. See
[pool-allocs-memory-planning.md](pool-allocs-memory-planning.md) for the
attribute, lowering, and grow-on-demand runtime contract.

### Disk-resident constants

A constant with `disk_resident` set is consumed only by gathers along axis 0,
which lower to wrappers that take the constant index instead of a data
pointer:

- `wrap_gather_from_file(state, constant_index, indices, output, axis, ...)` —
  same trailing arguments as `wrap_gather`; `axis` is normalized and must be
  `0`.
- `wrap_gather_block_quantized_from_file(state, constant_index, indices,
  scales, zero_points, output, ...)` — same trailing arguments as
  `wrap_gather_block_quantized`.

`constant_index` is the constant's `globalIndex` and is a compile-time
constant. For these entries `inference_init` maps the source file instead of
uploading it, and `hipdnn_ep_constant_get` returns null. See
[constant-handling-design.md](constant-handling-design.md#disk-resident-gather-tables)
for selection and the runtime read path.

### rocMLIR kernel dispatch

Each `hip.rocmlir` op lowers to one call:

```text
wrap_rocmlir(state, kernel_binary, func_name, block_size, grid_size,
             kernargs, N * sizeof(void*))
```

- `kernel_binary` is the code object that `hip-fuse-rocmlir-anchor` outlined and
  rocMLIR compiled. `func_name`, `block_size` and `grid_size` come from the
  same compile.
- `kernargs` holds `N` bare device pointers: the `ins` operands in order, then
  the `outs` operands in order.
- A kernel can have more than one result. rocMLIR appends one output argument
  per kernel function result, in result order, so the `outs` order is the
  result order. Extra results are chain values that are also read outside the
  kernel.
- Every operand must be contiguous; the lowering passes no layout metadata.

The runtime wrapper does not depend on the operand count, so a kernel with
more results needs no runtime change.

A kernel argument that rocMLIR marks `rock.prefill` must hold a given value
before every launch. A split-K kernel adds its partial sums into its output
with atomics, so it asks for that output to start at 0. The compile stamps
these arguments on the op as `prefill` (argument index, bytes per element,
element bit pattern), and each one lowers to a call before the launch, on the
same stream:

```text
wrap_rocmlir_prefill(state, kernargs[index], num_elements, bytes, pattern)
```

The autotuner fills the same arguments before every candidate launch, so a
split-K config is timed with its fill.

### Pre-compiled code-object dispatch

Each `hip.winograd_conv` op lowers to a copy of its argument template and one
call:

```text
memcpy(kernargs, kernargs_template, size)
store operand_ptr, kernargs + pointer_offsets[i]     (input, weights[, bias], output)
wrap_launch_code_object(state, code_object, func_name, block_size, grid_size,
                        kernargs, size)
```

- `code_object` is the loadable (ET_DYN) HSA code object that
  `hip-convert-conv-to-winograd` took from AMDMLSS, and `func_name` its kernel
  symbol, both NUL-safe module constants. Ops that selected the same kernel
  share one constant, so the runtime loads each kernel's module once.
- `kernargs_template` is the kernel's whole argument buffer, packed at compile
  time from AMDMLSS's argument descriptor; only the operand pointers are
  stored at launch. Every operand must be contiguous from its first element.
- The launch is 1-D: `grid_size` blocks of `block_size` threads, as AMDMLSS
  chose them. `wrap_launch_code_object` calls the runtime's
  `launch_code_object`, which `wrap_rocmlir` shares, and also sets the device
  error flag on failure.

See [winograd-conv.md](winograd-conv.md).

---

## Inference Failure Propagation

Generated inference graphs check `i32` results from `wrap_*` calls and the
If/Loop/Scan runtime drivers. Zero continues execution; a nonzero result
exits the current graph body and travels through any control-flow callback
and then through `main_graph` and `inference_compute`. The first status is
preserved even if stream synchronization also fails. The EP reports failure
without publishing or copying graph outputs. Runtime wrappers should return
status codes rather than throw through generated code. Other runtime calls,
including void-declared calls and pointer-returning allocations, are not
checked by this mechanism.

The failure path stops submitting graph operations; it does not cancel work
already queued on the GPU. It drains that work before returning input buffers
to the pool. HIPSR also tracks its graph-local host heap temporaries so the
early exit can release any whose normal deallocations were skipped. Device
errors that occur after a successful launch still use the final stream sync
and device error flag checks.

The public `inference_compute(state, inputs) -> i32` ABI does not change.
Existing compiled artifacts retain their old graph code and must be
regenerated to pick up the status checks.

## Consumers

| Consumer | Fields used | How |
|----------|-------------|-----|
| Runtime (`inference_init`) | `constants_filename`, `constants[i].offset`, `constants[i].disk_resident` | Reads `__metadata_blob`; opens constants file via `fs`; indexes into blob by offset; maps disk-resident sources |
| Any caller | all | Reads `__metadata_json` via `inference_get_metadata_json()` |

---

## Design Principles

**Durable serialized metadata goes through this schema.** Add a schema field
when information must be inspected by the loader or external consumers, or
must remain available independently of generated code. Compile-time values
used only to form calls inside the generated model may remain an internal
lowering contract, but must be documented by the owning design and must not be
described as part of `__metadata_blob`.

---

## Related Documents

- [constant-handling-design.md](constant-handling-design.md) — how `constants_filename`, `sizes`, and `offsets` fields are produced and consumed
- [pool-allocs-memory-planning.md](pool-allocs-memory-planning.md) — generated-code-only pool attributes and runtime calls
- [morphizen-ep-integration.md](morphizen-ep-integration.md) — JIT loader contract; `inference_init` public interface
- [compilation-options.md](compilation-options.md) — `constants_file` compilation option
